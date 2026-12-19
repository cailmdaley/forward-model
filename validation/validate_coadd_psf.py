"""Validate `narcissus.images.coaddition.coadd_psf_stamps`.

Checks three independent references:

1. **Analytic elliptical Gaussian mixture covariance** (with unequal sizes,
   ellipticities, exposure dropouts, and astrometric registration offsets):
   verifies that unweighted second moments `(T, g1, g2)` match
   `Sigma_coadd = sum_k w_k [Sigma_k + (mu_k - mu_bar)(mu_k - mu_bar)^T]`.
2. **Independent pure-NumPy separable Lanczos-3 resampler** (the exact
   `sinc(u) * sinc(u/3)` kernel used by SWarp `LANCZOS3`): checks pixel-level
   parity across fractional shifts in `[0, 0.5]` px.
3. **Sub-pixel resampling broadening across sampling ratios `FWHM / pixel`**
   (from critically sampled `2.0 px` to well-sampled `5.0 px`, including
   MegaCam-like `3.74 px`) comparing `lanczos3`, `lanczos5`, and `lanczos15`
   when single-exposure Moffat (`beta = 3.5`) stamps rendered at sub-pixel
   offsets `(+ox, +oy)` are shifted back by `(-ox, -oy)` and coadded.

Run on Slurm:

    sbatch --account=def-waerbeke_cpu --cpus-per-task=4 --mem=16G --time=00:15:00 \
        --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \
        validation/slurm/run.sh python validation/validate_coadd_psf.py
"""

from __future__ import annotations

import json
from pathlib import Path

import galsim
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from narcissus.images import coadd_psf_stamps


def _unweighted_moments(stamp: np.ndarray) -> tuple[float, float, float, float, float]:
    ny, nx = stamp.shape
    x = np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)
    y = np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)
    xx, yy = np.meshgrid(x, y)
    w = stamp / float(np.sum(stamp))
    cx = float(np.sum(w * xx))
    cy = float(np.sum(w * yy))
    dx = xx - cx
    dy = yy - cy
    mxx = float(np.sum(w * dx * dx))
    myy = float(np.sum(w * dy * dy))
    mxy = float(np.sum(w * dx * dy))
    t = mxx + myy
    det = max(mxx * myy - mxy * mxy, 0.0)
    denom = t + 2.0 * np.sqrt(det)
    return cx, cy, t, (mxx - myy) / denom, 2.0 * mxy / denom


def _hsm_moments(stamp: np.ndarray) -> tuple[float, float, float, float, float]:
    im = galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), scale=1.0)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0:
        raise RuntimeError(f"FindAdaptiveMom failed with status {res.moments_status}")
    cen = 0.5 * (stamp.shape[0] + 1)
    return (
        float(res.moments_centroid.x - cen),
        float(res.moments_centroid.y - cen),
        float(2.0 * res.moments_sigma**2),
        float(res.observed_shape.g1),
        float(res.observed_shape.g2),
    )


def _gaussian_cov(sigma: float, g1: float, g2: float) -> np.ndarray:
    g2_norm = g1 * g1 + g2 * g2
    s_mat = np.array([[1.0 + g1, g2], [g2, 1.0 - g1]], dtype=np.float64) / np.sqrt(1.0 - g2_norm)
    return (sigma * sigma) * (s_mat @ s_mat)


def _numpy_lanczos3_shift(stamp: np.ndarray, dx: float, dy: float) -> np.ndarray:
    ny, nx = stamp.shape
    a = 3

    def _k1d(n: int, d: float) -> np.ndarray:
        i = np.arange(n, dtype=np.float64)[:, None]
        j = np.arange(n, dtype=np.float64)[None, :]
        u = i - d - j
        return np.where(np.abs(u) < a, np.sinc(u) * np.sinc(u / a), 0.0)

    out = _k1d(ny, dy) @ stamp @ _k1d(nx, dx).T
    return out / float(out.sum())


def main() -> None:
    stamp_n = 65

    # 1. Analytic Gaussian mixture covariance (full, dropout, and astrometric jitter)
    sigmas = [2.2, 2.6, 3.0, 3.4, 2.8]
    g1s = [0.06, -0.04, 0.02, -0.05, 0.03]
    g2s = [-0.03, 0.05, -0.02, 0.04, -0.01]
    weights = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    offsets = np.array([[+0.35, -0.15], [-0.25, +0.30], [0.10, 0.20], [-0.30, -0.25], [0.05, -0.10]])

    stamps_g = []
    covs_g = []
    for sig, g1, g2 in zip(sigmas, g1s, g2s):
        im = galsim.Gaussian(sigma=sig).shear(g1=g1, g2=g2).drawImage(
            nx=stamp_n, ny=stamp_n, scale=1.0, method="no_pixel"
        ).array
        stamps_g.append(im / float(im.sum()))
        covs_g.append(_gaussian_cov(sig, g1, g2))

    analytic_checks = {}
    cases = [
        ("full_5exp_zero_shift", np.ones(5, dtype=bool), None, "lanczos15"),
        ("dropout_exp0_zero_shift", np.array([False, True, True, True, True]), None, "lanczos15"),
        ("full_5exp_astrometric_jitter_lanczos15", np.ones(5, dtype=bool), offsets, "lanczos15"),
        ("full_5exp_astrometric_jitter_lanczos3", np.ones(5, dtype=bool), offsets, "lanczos3"),
    ]
    for name, cov_mask, sh, interp in cases:
        coadd = coadd_psf_stamps(stamps_g, np.where(cov_mask, weights, 0.0), shifts_px=sh, interpolant=interp)
        cx, cy, t, g1, g2 = _unweighted_moments(coadd)
        w_eff = np.where(cov_mask, weights, 0.0)
        w_eff = w_eff / w_eff.sum()
        mu = np.zeros((5, 2)) if sh is None else sh
        mu_bar = np.sum(w_eff[:, None] * mu, axis=0)
        cov_exp = np.zeros((2, 2))
        for k in range(5):
            if not cov_mask[k]:
                continue
            dmu = mu[k] - mu_bar
            cov_exp += w_eff[k] * (covs_g[k] + np.outer(dmu, dmu))
        t_exp = float(cov_exp[0, 0] + cov_exp[1, 1])
        denom = t_exp + 2.0 * np.sqrt(float(np.linalg.det(cov_exp)))
        g1_exp = float((cov_exp[0, 0] - cov_exp[1, 1]) / denom)
        g2_exp = float(2.0 * cov_exp[0, 1] / denom)
        analytic_checks[name] = {
            "t_measured_px2": t,
            "t_analytic_px2": t_exp,
            "rel_t_err": float(t / t_exp - 1.0),
            "dg1_err": float(g1 - g1_exp),
            "dg2_err": float(g2 - g2_exp),
            "centroid_err_px": float(np.hypot(cx - mu_bar[0], cy - mu_bar[1])),
        }

    # 2. Parity with independent pure-NumPy Lanczos-3 resampler across sub-pixel shifts
    moffat_base = galsim.Moffat(beta=3.5, fwhm=3.74).drawImage(nx=49, ny=49, scale=1.0).array
    moffat_base /= float(moffat_base.sum())
    phases = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    lanczos3_parity = []
    for d in phases:
        ours = coadd_psf_stamps(
            [moffat_base], np.array([1.0]), shifts_px=np.array([[d, 0.5 * d]]), interpolant="lanczos3"
        )
        ref = _numpy_lanczos3_shift(moffat_base, d, 0.5 * d)
        max_rel = float(np.max(np.abs(ours - ref)) / np.max(ref))
        lanczos3_parity.append({"dx_px": d, "dy_px": 0.5 * d, "max_pix_rel_peak": max_rel})

    # 3. Sub-pixel resampling broadening across sampling ratios FWHM / pixel and interpolants
    # Simulate 5-exposure dithered Moffat (beta=3.5) PSFs rendered with pixel convolution at
    # random sub-pixel offsets (+ox, +oy) and resampled back to (0, 0) via shifts_px = -offsets.
    rng = np.random.default_rng(42)
    n_exp = 5
    subpix_offsets = rng.uniform(-0.5, 0.5, size=(n_exp, 2))
    exp_fwhm_rel = np.array([0.88, 0.95, 1.00, 1.07, 1.12])
    exp_e1 = np.array([0.03, -0.02, 0.01, -0.03, 0.02])
    exp_e2 = np.array([-0.02, 0.03, -0.01, 0.01, -0.02])
    exp_w = np.array([0.28, 0.24, 0.20, 0.16, 0.12])

    fwhm_grid = [2.0, 2.5, 3.0, 3.74, 4.5, 5.0]
    resampling_sweep: dict[str, list[dict[str, float]]] = {k: [] for k in ("lanczos3", "lanczos5", "lanczos15")}
    for fwhm_px in fwhm_grid:
        # Exact continuous-space reference coadd (drawn with pixel convolution, zero resampling error)
        ref_comps = [
            galsim.Moffat(beta=3.5, fwhm=fwhm_px * r, flux=float(w)).shear(g1=float(e1), g2=float(e2))
            for r, w, e1, e2 in zip(exp_fwhm_rel, exp_w, exp_e1, exp_e2)
        ]
        ref_im = galsim.Add(ref_comps).drawImage(nx=49, ny=49, scale=1.0).array
        ref_im /= float(ref_im.sum())
        _, _, t_ref, g1_ref, g2_ref = _hsm_moments(ref_im)

        # Single-exposure stamps rendered with sub-pixel offset (+ox, +oy)
        exp_stamps = []
        for r, e1, e2, (ox, oy) in zip(exp_fwhm_rel, exp_e1, exp_e2, subpix_offsets):
            im = (
                galsim.Moffat(beta=3.5, fwhm=fwhm_px * r)
                .shear(g1=float(e1), g2=float(e2))
                .drawImage(nx=49, ny=49, scale=1.0, offset=(float(ox), float(oy)))
                .array
            )
            exp_stamps.append(im / float(im.sum()))

        for interp in ("lanczos3", "lanczos5", "lanczos15"):
            coadd_im = coadd_psf_stamps(
                exp_stamps, exp_w, shifts_px=-subpix_offsets, interpolant=interp
            )
            _, _, t_c, g1_c, g2_c = _hsm_moments(coadd_im)
            resampling_sweep[interp].append(
                {
                    "fwhm_px": fwhm_px,
                    "dt_over_t": float(t_c / t_ref - 1.0),
                    "dg_abs": float(np.hypot(g1_c - g1_ref, g2_c - g2_ref)),
                    "max_pix_rel_peak": float(np.max(np.abs(coadd_im - ref_im)) / np.max(ref_im)),
                }
            )

    # 3b. Single-exposure phase curve at MegaCam-like FWHM = 3.74 px vs critically sampled 2.2 px
    phase_grid = np.linspace(0.0, 0.5, 11)
    phase_curves: dict[str, list[dict[str, float]]] = {}
    for label, fwhm_px in (("fwhm_2.2px", 2.2), ("fwhm_3.74px", 3.74)):
        ref_im = galsim.Moffat(beta=3.5, fwhm=fwhm_px).drawImage(nx=49, ny=49, scale=1.0).array
        ref_im /= float(ref_im.sum())
        _, _, t_ref, _, _ = _hsm_moments(ref_im)
        pts = []
        for d in phase_grid:
            st = galsim.Moffat(beta=3.5, fwhm=fwhm_px).drawImage(
                nx=49, ny=49, scale=1.0, offset=(float(d), 0.0)
            ).array
            st /= float(st.sum())
            resamp = coadd_psf_stamps(
                [st], np.array([1.0]), shifts_px=np.array([[-float(d), 0.0]]), interpolant="lanczos3"
            )
            _, _, t_r, g1_r, _ = _hsm_moments(resamp)
            pts.append(
                {
                    "offset_px": float(d),
                    "dt_over_t": float(t_r / t_ref - 1.0),
                    "dg1": float(g1_r),
                }
            )
        phase_curves[label] = pts

    summary = {
        "galsim_version": galsim.__version__,
        "analytic_gaussian_mixture": analytic_checks,
        "numpy_lanczos3_parity": lanczos3_parity,
        "resampling_broadening_5exp": resampling_sweep,
        "lanczos3_phase_curves": phase_curves,
    }
    out_json = Path("validation/results/coadd_psf_validation.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Figure
    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # Left: 5-exposure coadd sub-pixel resampling broadening vs FWHM / pixel
    ax = axes[0]
    for interp, lbl in (("lanczos3", "Lanczos-3 (SWarp)"), ("lanczos5", "Lanczos-5"), ("lanczos15", "Lanczos-15")):
        ax.semilogy(
            [r["fwhm_px"] for r in resampling_sweep[interp]],
            [abs(r["dt_over_t"]) for r in resampling_sweep[interp]],
            "o-",
            label=lbl,
        )
    ax.axvline(3.74, color="0.5", linestyle=":", linewidth=1.0, label="MegaCam 0.70\" (3.74 px)")
    ax.set_xlabel("PSF sampling [FWHM / pixel]")
    ax.set_ylabel(r"Resampling size error $|\Delta T / T|$")
    ax.set_title("5-exposure coadd resampling vs continuous GalSim")
    ax.set_ylim(top=1.0)
    ax.legend(loc="upper right")

    # Right: Lanczos-3 fractional-pixel phase broadening at 2.2 px vs 3.74 px
    ax = axes[1]
    for label, disp in (("fwhm_2.2px", "FWHM = 2.2 px (near-critical)"), ("fwhm_3.74px", "FWHM = 3.74 px (MegaCam 0.70\")")):
        ax.plot(
            [p["offset_px"] for p in phase_curves[label]],
            [100.0 * p["dt_over_t"] for p in phase_curves[label]],
            "o-",
            label=disp,
        )
    ax.set_xlabel("Sub-pixel shift offset $\\delta x$ [pixel]")
    ax.set_ylabel(r"Lanczos-3 broadening $\Delta T / T$ [%]")
    ax.set_title("Single-exposure Lanczos-3 phase curve")
    ax.legend(loc="lower left")

    fig.tight_layout()
    out_fig = Path("docs/figures/coadd_psf_validation.png")
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig)
    plt.close(fig)

    print("Analytic Gaussian mixture (zero shift) |dT/T|:", f"{abs(analytic_checks['full_5exp_zero_shift']['rel_t_err']):.3e}")
    print("Analytic Gaussian mixture (jitter, lanczos15) |dT/T|:", f"{abs(analytic_checks['full_5exp_astrometric_jitter_lanczos15']['rel_t_err']):.3e}")
    print("NumPy Lanczos-3 max pixel parity error:", f"{max(r['max_pix_rel_peak'] for r in lanczos3_parity):.3e}")
    for interp in ("lanczos3", "lanczos5", "lanczos15"):
        r374 = [r for r in resampling_sweep[interp] if abs(r["fwhm_px"] - 3.74) < 0.01][0]
        r200 = [r for r in resampling_sweep[interp] if abs(r["fwhm_px"] - 2.0) < 0.01][0]
        print(f"{interp}: FWHM=2.0px dT/T={r200['dt_over_t']:+.3e}, FWHM=3.74px dT/T={r374['dt_over_t']:+.3e}")


if __name__ == "__main__":
    main()
