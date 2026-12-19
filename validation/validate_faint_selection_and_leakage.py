"""Closure check for ``narcissus.images.systematics`` injection and diagnostic primitives.

Exercises and asserts four foundational invariants used in the UNIONS v2.1.0-rc.2
faint-galaxy systematics injection studies:

1. Exact 90-degree antithetic noise pairing at zero PSF ellipticity (pixel-wise
   rotational residual and circular template S/N agreement to machine precision).
2. Constant-determinant counter-stretched detection kernels across stretch
   strengths ``lambda in {0.0, 0.6, 1.0}`` (L2 pixel-noise norm invariance).
3. SExtractor-style coadd detection and deblending (isolated large galaxy stays
   unshredded while a 2.0-arcsec pair is resolved with UberSeg neighbour masking).
4. Unbiased recovery of exposure-wide PSF-aligned covariance by
   ``cross_ccd_exposure_covariance`` in the presence of large shape noise.

Usage:
    python validation/validate_faint_selection_and_leakage.py [--out summary.json]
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


def run_closure_verification(seed: int = 42) -> dict[str, object]:
    """Run and assert self-contained closure checks on all systematics primitives."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # 1. Exact 90-degree antithetic noise pairing at P = 0.
    gal = GalaxyParams(profile="sersic", flux=ab_mag_to_adu(22.2), hlr=0.38, g1=0.18, g2=-0.12, sersic_n=1.2)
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
    snr0 = compute_template_snr(s0["images"], s0["weights"])
    snr1 = compute_template_snr(s1["images"], s1["weights"])
    assert rot_residual < 1e-10, f"antithetic rot90 residual too large: {rot_residual}"
    assert abs(snr0 - snr1) < 1e-10, f"antithetic template S/N mismatch: {abs(snr0 - snr1)}"

    # 2. Constant-determinant counter-stretched kernel sweep (lambda = 0, 0.6, 1.0).
    ep_psf = EpochCondition(fwhm=0.72, g1_psf=0.05, g2_psf=-0.03, psf_kind="moffat", moffat_beta=3.0)
    psf = render_multiepoch_scene(GalaxyParams(profile="gaussian", flux=1000.0, hlr=0.3), [ep_psf])["psfs"][0]
    norms = {
        f"lam_{lam:.1f}": float(
            np.linalg.norm(make_counter_stretched_kernel(psf, base_fwhm_px=3.0, size=15, stretch_fraction=lam))
        )
        for lam in (0.0, 0.6, 1.0)
    }
    assert np.isclose(norms["lam_0.6"], norms["lam_0.0"], rtol=0.02)
    assert np.isclose(norms["lam_1.0"], norms["lam_0.0"], rtol=0.02)

    # 3. Close-pair (2.0 arcsec) deblending vs isolated large-galaxy (hlr=0.75 arcsec) unshredded check.
    gal_lg = GalaxyParams(profile="sersic", flux=ab_mag_to_adu(22.2), hlr=0.75, g1=0.15, g2=-0.10, sersic_n=1.2)
    comp = CompanionSpec(sep_arcsec=2.0, pos_angle_rad=0.4, flux_ratio=0.75, hlr_arcsec=0.35)
    sc_iso = render_multiepoch_scene(gal_lg, [ep_psf] * 3, rng=rng)
    sc_pair = render_multiepoch_scene(gal, [ep_psf] * 3, companions=[comp], rng=rng)
    crms = MEGAM_SKY_RMS / np.sqrt(3.0)
    det_iso = detect_and_mask_stamp(sc_iso["images"].mean(axis=0), crms, filter_kernel=SEXTRACTOR_GAUSS_3P0_7X7)
    det_pair = detect_and_mask_stamp(sc_pair["images"].mean(axis=0), crms, filter_kernel=SEXTRACTOR_GAUSS_3P0_7X7)
    assert det_iso["detected"] and not det_iso["has_neighbour"], "isolated large galaxy was shredded"
    assert det_pair["detected"] and det_pair["has_neighbour"], "2.0-arcsec pair was not deblended"

    # 4. Unbiased cross-CCD exposure covariance closure.
    n_exp, n_ccd, n_per = 60, 20, 25
    exp_id = np.repeat(np.arange(n_exp), n_ccd * n_per)
    ccd_id = np.tile(np.repeat(np.arange(n_ccd), n_per), n_exp)
    p1_e = rng.normal(0.0, 0.035, size=n_exp)
    p2_e = rng.normal(0.0, 0.035, size=n_exp)
    alpha_true = 0.08
    p1 = p1_e[exp_id]
    p2 = p2_e[exp_id]
    e1 = alpha_true * p1 + rng.normal(0.0, 0.25, size=len(exp_id))
    e2 = alpha_true * p2 + rng.normal(0.0, 0.25, size=len(exp_id))
    cov = cross_ccd_exposure_covariance(exp_id, ccd_id, e1, e2, p1, p2)
    expected = float(alpha_true**2 * np.mean(p1_e**2 + p2_e**2))
    assert abs(cov["xi_plus"] - expected) < 3.0 * cov["xi_plus_err"], (
        f"cross-CCD xi+ {cov['xi_plus']} inconsistent with expected {expected}"
    )

    return {
        "antithetic_rot90_max_residual": rot_residual,
        "antithetic_snr_diff": abs(snr0 - snr1),
        "counter_kernel_l2_norms": norms,
        "isolated_large_has_neighbour": bool(det_iso["has_neighbour"]),
        "close_2p0_has_neighbour": bool(det_pair["has_neighbour"]),
        "cross_ccd_expected_xip": expected,
        "cross_ccd_measured_xip": cov["xi_plus"],
        "cross_ccd_measured_xip_err": cov["xi_plus_err"],
        "elapsed_s": time.time() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    res = run_closure_verification()
    text = json.dumps(res, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
