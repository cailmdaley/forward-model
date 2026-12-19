"""Unit tests for narcissus.images.systematics injection and diagnostic primitives."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from narcissus.images.rendering import GalaxyParams
from narcissus.images.systematics import (
    CompanionSpec,
    EpochCondition,
    ab_mag_to_adu,
    compose_reduced_shear,
    compute_template_snr,
    cross_ccd_exposure_covariance,
    detect_and_mask_stamp,
    make_counter_stretched_kernel,
    render_multiepoch_scene,
)


def test_compose_reduced_shear_limits():
    # Orthogonal / small-shear consistency and inversion.
    g1, g2 = compose_reduced_shear(0.2, -0.1, 0.025, 0.0)
    g1_back, g2_back = compose_reduced_shear(g1, g2, -0.025, 0.0)
    assert np.isclose(g1_back, 0.2, atol=1e-12)
    assert np.isclose(g2_back, -0.1, atol=1e-12)


def test_render_multiepoch_scene_crn_and_flux():
    gal = GalaxyParams(profile="exponential", flux=ab_mag_to_adu(22.0), hlr=0.4, g1=0.15, g2=-0.10)
    epochs = [
        EpochCondition(fwhm=0.65, g1_psf=0.04, g2_psf=-0.02, sky_rms=15.0, dx_dither=0.2, dy_dither=-0.3),
        EpochCondition(fwhm=0.80, g1_psf=-0.03, g2_psf=0.03, sky_rms=16.0, dx_dither=-0.1, dy_dither=0.4),
    ]
    rng = np.random.default_rng(123)
    nc = rng.standard_normal((2, 51, 51))
    mc = rng.standard_normal((2, 51, 51))
    s_p = render_multiepoch_scene(gal, epochs, shear=(0.025, 0.0), noise_cube=nc, mcal_noise_cube=mc)
    s_m = render_multiepoch_scene(gal, epochs, shear=(-0.025, 0.0), noise_cube=nc, mcal_noise_cube=mc)

    assert s_p["images"].shape == (2, 51, 51)
    assert np.allclose(s_p["psfs"].sum(axis=(1, 2)), 1.0, atol=1e-6)
    # CRN: noise realizations match identically across paired shear arms.
    assert np.allclose(s_p["images"] - s_p["clean_images"], s_m["images"] - s_m["clean_images"])
    assert np.allclose(s_p["noises"], s_m["noises"])
    # Flux conservation within 2% on 51x51 stamp for hlr=0.4" galaxy.
    assert np.isclose(s_p["clean_images"][0].sum(), gal.flux, rtol=0.02)


def test_counter_stretched_kernel_rounds_elliptical_psf():
    ep = EpochCondition(fwhm=0.75, g1_psf=0.05, g2_psf=-0.03, psf_kind="moffat", moffat_beta=3.0)
    scene = render_multiepoch_scene(
        GalaxyParams(profile="gaussian", flux=1000.0, hlr=0.3),
        [ep],
        stamp_size=51,
    )
    psf = scene["psfs"][0]
    ker = make_counter_stretched_kernel(psf, base_fwhm_px=3.0, size=15)
    assert ker.shape == (15, 15)
    assert np.isclose(ker.sum(), 1.0, atol=1e-10)
    conv = ndimage.convolve(psf, ker, mode="constant", cval=0.0)
    # Measure central second moments of convolved PSF: ellipticity must be < 5e-3.
    yy, xx = np.mgrid[0:51, 0:51] - 25.0
    w = np.exp(-0.5 * (xx * xx + yy * yy) / 9.0) * conv
    mxx = (w * xx * xx).sum() / w.sum()
    myy = (w * yy * yy).sum() / w.sum()
    mxy = (w * xx * yy).sum() / w.sum()
    e1 = (mxx - myy) / (mxx + myy)
    e2 = 2.0 * mxy / (mxx + myy)
    assert np.hypot(e1, e2) < 5e-3

    # Constant-determinant invariant: L2 pixel-noise norm matches round Gaussian across stretch_fraction.
    ker_round = make_counter_stretched_kernel(psf, base_fwhm_px=3.0, size=15, stretch_fraction=0.0)
    ker_half = make_counter_stretched_kernel(psf, base_fwhm_px=3.0, size=15, stretch_fraction=0.5)
    assert np.isclose(np.linalg.norm(ker), np.linalg.norm(ker_round), rtol=0.03)
    assert np.isclose(np.linalg.norm(ker_half), np.linalg.norm(ker_round), rtol=0.03)
    # Partial stretch_fraction=0.5 interpolates convolved ellipticity strictly between round and full.
    conv_r = ndimage.convolve(psf, ker_round, mode="constant", cval=0.0)
    conv_h = ndimage.convolve(psf, ker_half, mode="constant", cval=0.0)
    def _e_mag(img):
        ww = np.exp(-0.5 * (xx * xx + yy * yy) / 9.0) * img
        sxx = (ww * xx * xx).sum() / ww.sum()
        syy = (ww * yy * yy).sum() / ww.sum()
        sxy = (ww * xx * yy).sum() / ww.sum()
        return float(np.hypot((sxx - syy) / (sxx + syy), 2.0 * sxy / (sxx + syy)))
    assert _e_mag(conv) < _e_mag(conv_h) < _e_mag(conv_r)


def test_detect_and_mask_stamp_resolves_pair_and_uberseg():
    gal = GalaxyParams(profile="exponential", flux=ab_mag_to_adu(22.0), hlr=0.35)
    comp = CompanionSpec(sep_arcsec=2.0, pos_angle_rad=0.0, flux_ratio=0.8, hlr_arcsec=0.35)
    ep = EpochCondition(fwhm=0.70, g1_psf=0.0, g2_psf=0.0, sky_rms=15.0)
    scene = render_multiepoch_scene(gal, [ep], companions=[comp], stamp_size=51)
    det_u = detect_and_mask_stamp(scene["clean_images"][0], 15.0, blend_handling="uberseg")
    det_n = detect_and_mask_stamp(scene["clean_images"][0], 15.0, blend_handling="noisefill")
    assert det_u["detected"]
    assert det_u["has_neighbour"]
    assert det_u["n_objects"] >= 2
    assert abs(det_u["cen_dx_px"]) < 0.3
    assert abs(det_u["cen_dy_px"]) < 0.3
    # UberSeg masks Voronoi half-plane (more pixels than noisefill's direct seg mask).
    assert det_u["neighbour_mask"].sum() > det_n["neighbour_mask"].sum() > 0

    # Isolated noisy stamp must have < 2% false neighbour detections (no sky noise islands).
    rng = np.random.default_rng(99)
    n_false = 0
    sc_iso = render_multiepoch_scene(gal, [ep], stamp_size=51)
    for _ in range(50):
        noisy = sc_iso["clean_images"][0] + rng.normal(0.0, 15.0 / np.sqrt(3.0), size=(51, 51))
        d = detect_and_mask_stamp(noisy, 15.0 / np.sqrt(3.0), blend_handling="uberseg")
        if d["has_neighbour"]:
            n_false += 1
    assert n_false <= 2


def test_template_snr_scales_with_flux():
    ep = EpochCondition(fwhm=0.70, sky_rms=15.0)
    s1 = render_multiepoch_scene(GalaxyParams(profile="gaussian", flux=1000.0, hlr=0.35), [ep])
    s2 = render_multiepoch_scene(GalaxyParams(profile="gaussian", flux=2000.0, hlr=0.35), [ep])
    snr1 = compute_template_snr(s1["clean_images"], s1["weights"])
    snr2 = compute_template_snr(s2["clean_images"], s2["weights"])
    assert np.isclose(snr2 / snr1, 2.0, rtol=1e-12)


def test_empirical_psf_image_is_not_double_sheared():
    ep_ref = EpochCondition(fwhm=0.72, g1_psf=0.05, g2_psf=-0.03, psf_kind="moffat", moffat_beta=3.0)
    sc_ref = render_multiepoch_scene(GalaxyParams(profile="gaussian", flux=1000.0, hlr=0.3), [ep_ref])
    stamp = sc_ref["psfs"][0]
    ep_emp = EpochCondition(fwhm=0.72, g1_psf=0.05, g2_psf=-0.03, psf_image=stamp)
    spec = ep_emp.to_psf_spec()
    assert spec.g1 == 0.0 and spec.g2 == 0.0
    # When g1_psf/g2_psf are omitted on an empirical stamp, psf_g is measured from the stamp.
    sc_emp = render_multiepoch_scene(
        GalaxyParams(profile="gaussian", flux=1000.0, hlr=0.3),
        [EpochCondition(fwhm=0.72, psf_image=stamp)],
    )
    assert np.isclose(sc_emp["psf_g"][0, 0], 0.05, atol=0.006)
    assert np.isclose(sc_emp["psf_g"][0, 1], -0.03, atol=0.006)


def test_cross_ccd_exposure_covariance_unbiased():
    rng = np.random.default_rng(7)
    n_exp = 60
    n_ccd = 20
    n_per_ccd = 25
    n_tot = n_exp * n_ccd * n_per_ccd

    exp_id = np.repeat(np.arange(n_exp), n_ccd * n_per_ccd)
    ccd_id = np.tile(np.repeat(np.arange(n_ccd), n_per_ccd), n_exp)
    # True exposure-wide PSF ellipticity and known PSF-aligned leakage alpha = 0.08.
    p1_true = rng.normal(0.0, 0.03, size=n_exp)
    p2_true = rng.normal(0.0, 0.03, size=n_exp)
    alpha = 0.08
    p1 = p1_true[exp_id]
    p2 = p2_true[exp_id]
    # Add large independent shape noise (sigma = 0.3) that must cancel across CCDs.
    e1 = alpha * p1 + rng.normal(0.0, 0.3, size=n_tot)
    e2 = alpha * p2 + rng.normal(0.0, 0.3, size=n_tot)

    res = cross_ccd_exposure_covariance(exp_id, ccd_id, e1, e2, p1, p2)
    expected = float(alpha**2 * np.mean(p1_true**2 + p2_true**2))
    assert res["n_exp"] == n_exp
    assert abs(res["xi_plus"] - expected) < 3.0 * res["xi_plus_err"]
    assert abs(res["power_along_psf"] - expected) < 3.0 * res["power_along_psf_err"]
    assert abs(res["power_across_psf"]) < 3.0 * res["power_across_psf_err"]
