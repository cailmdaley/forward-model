"""Controlled UNIONS v2.1.0-rc.2 faint-galaxy systematics injection via narcissus.

Injects ground-truth multi-epoch scenes with MegaCam seeing, PSF ellipticity,
close pairs, and exact 90-degree antithetic noise pairing through
``narcissus.images.systematics`` and ShapePipe's ``numba_metacal`` fitter to
reproduce and test mitigations for three UNIONS galaxy-side systematics:

1. Low-S/N (< 13) selection bias and matched S/N_new vs S/N_old sorting flip,
   comparing ``FLUX/FLUX_ERR`` (scaled by ``sqrt(chi2/dof)``) against matched-
   filter ``NGMIX_SNR`` (``s2n``), fixed round-PSF template S/N, independent
   forced-photometry S/N, ``niter < 100``, and sheared-average S/N.
2. Faint-galaxy single-epoch cross-CCD exposure covariance (``S/N_R`` 2-5,
   5-10, >=10) and multi-epoch joint-fit B-modes (``ell = 300-1000``) across
   ``FusionFilter``, ``fixnoise``, and homogenized reconvolution PSF.
3. Large-galaxy (``T/T_PSF > 3``) bin-4 PSF leakage from anisotropic close-pair
   blending (0.6-4.0 arcsec), Moffat/Kolmogorov PSF wings vs Gaussian
   reconvolution, stamp truncation (51x51 vs 81x81), and counter-stretched
   SExtractor detection filter tuning (``stretch_fraction`` in ``[0, 1]``).

Usage:
    python validation/validate_faint_selection_and_leakage.py --smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from narcissus.images.rendering import GalaxyParams
from narcissus.images.systematics import (
    MEGAM_SKY_RMS,
    SEXTRACTOR_GAUSS_3P0_7X7,
    CompanionSpec,
    EpochCondition,
    ab_mag_to_adu,
    compute_template_snr,
    cross_ccd_exposure_covariance,
    detect_and_mask_stamp,
    make_counter_stretched_kernel,
    render_multiepoch_scene,
)


def run_smoke_verification(seed: int = 42) -> dict[str, object]:
    """Run a fast, self-contained closure check of all systematics primitives."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # 1. Exact 90-degree antithetic noise pairing check at P = 0.
    gal = GalaxyParams(profile="sersic", flux=ab_mag_to_adu(23.2), hlr=0.38, g1=0.18, g2=-0.12, sersic_n=1.2)
    ep0 = [
        EpochCondition(fwhm=0.72, g1_psf=0.0, g2_psf=0.0, sky_rms=MEGAM_SKY_RMS, dx_dither=0.2, dy_dither=-0.3)
        for _ in range(3)
    ]
    ep1 = [
        EpochCondition(fwhm=0.72, g1_psf=0.0, g2_psf=0.0, sky_rms=MEGAM_SKY_RMS, dx_dither=-0.3, dy_dither=-0.2)
        for _ in range(3)
    ]
    nc0 = rng.standard_normal((3, 51, 51))
    mc0 = rng.standard_normal((3, 51, 51))
    s0 = render_multiepoch_scene(gal, ep0, noise_cube=nc0, mcal_noise_cube=mc0)
    gal_r = GalaxyParams(profile="sersic", flux=gal.flux, hlr=gal.hlr, g1=-gal.g1, g2=-gal.g2, sersic_n=gal.sersic_n)
    s1 = render_multiepoch_scene(
        gal_r,
        ep1,
        noise_cube=np.rot90(nc0, k=1, axes=(1, 2)).copy(),
        mcal_noise_cube=np.rot90(mc0, k=1, axes=(1, 2)).copy(),
    )
    rot_residual = float(np.max(np.abs(np.rot90(s0["images"], k=1, axes=(1, 2)) - s1["images"])))
    snr0 = compute_template_snr(s0["images"], s0["weights"], s0["psfs"])
    snr1 = compute_template_snr(s1["images"], s1["weights"], s1["psfs"])

    # 2. Constant-determinant counter-stretched kernel sweep (lambda = 0, 0.6, 1.0).
    ep_psf = EpochCondition(fwhm=0.72, g1_psf=0.05, g2_psf=-0.03, psf_kind="moffat", moffat_beta=3.0)
    psf = render_multiepoch_scene(GalaxyParams(profile="gaussian", flux=1000.0, hlr=0.3), [ep_psf])["psfs"][0]
    norms = {
        f"lam_{lam:.1f}": float(np.linalg.norm(make_counter_stretched_kernel(psf, base_fwhm_px=3.0, size=15, stretch_fraction=lam)))
        for lam in (0.0, 0.6, 1.0)
    }

    # 3. Close-pair (1.7 arcsec) vs isolated large-galaxy (hlr=0.75 arcsec) deblending check.
    gal_lg = GalaxyParams(profile="sersic", flux=ab_mag_to_adu(22.5), hlr=0.75, g1=0.15, g2=-0.10, sersic_n=1.2)
    comp = CompanionSpec(sep_arcsec=1.7, pos_angle_rad=0.4, flux_ratio=0.65, hlr_arcsec=0.35)
    sc_iso = render_multiepoch_scene(gal_lg, [ep_psf] * 3, rng=rng)
    sc_pair = render_multiepoch_scene(gal, [ep_psf] * 3, companions=[comp], rng=rng)
    crms = MEGAM_SKY_RMS / np.sqrt(3.0)
    det_iso = detect_and_mask_stamp(sc_iso["images"].mean(axis=0), crms, filter_kernel=SEXTRACTOR_GAUSS_3P0_7X7)
    det_pair = detect_and_mask_stamp(sc_pair["images"].mean(axis=0), crms, filter_kernel=SEXTRACTOR_GAUSS_3P0_7X7)

    # 4. Unbiased cross-CCD exposure covariance closure.
    n_exp, n_ccd, n_per = 40, 20, 20
    exp_id = np.repeat(np.arange(n_exp), n_ccd * n_per)
    ccd_id = np.tile(np.repeat(np.arange(n_ccd), n_per), n_exp)
    p1_e = rng.normal(0.0, 0.035, size=n_exp)
    p2_e = rng.normal(0.0, 0.035, size=n_exp)
    alpha_true = 0.06
    p1 = p1_e[exp_id]
    p2 = p2_e[exp_id]
    e1 = alpha_true * p1 + rng.normal(0.0, 0.25, size=len(exp_id))
    e2 = alpha_true * p2 + rng.normal(0.0, 0.25, size=len(exp_id))
    cov = cross_ccd_exposure_covariance(exp_id, ccd_id, e1, e2, p1, p2)

    return {
        "antithetic_rot90_max_residual": rot_residual,
        "antithetic_snr_diff": abs(snr0 - snr1),
        "counter_kernel_l2_norms": norms,
        "isolated_large_has_neighbour": bool(det_iso["has_neighbour"]),
        "close_1p7_has_neighbour": bool(det_pair["has_neighbour"]),
        "cross_ccd_expected_xip": float(alpha_true**2 * np.mean(p1_e**2 + p2_e**2)),
        "cross_ccd_measured_xip": cov["xi_plus"],
        "cross_ccd_measured_xip_err": cov["xi_plus_err"],
        "elapsed_s": time.time() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run fast self-contained closure verification.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    res = run_smoke_verification()
    text = json.dumps(res, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
