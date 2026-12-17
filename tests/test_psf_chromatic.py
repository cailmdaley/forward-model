"""Unit tests for `narcissus.images.psf.chromatic`."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.chromatic import (
    ChromaticPsfMoments,
    chromatic_psf_moments,
    load_bandpass,
    sed_photon_weights,
    sed_weighted_psf,
)


def _image_unweighted_moments(
    image: np.ndarray, pixel_scale: float
) -> tuple[float, float, float, float, float]:
    """Return `(cx, cy, T, g1, g2)` in arcsec / shear units from a unit-sum stamp."""
    ny, nx = image.shape
    x = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * pixel_scale
    y = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * pixel_scale
    xx, yy = np.meshgrid(x, y)
    w = image / float(np.sum(image))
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


def test_load_bandpass_bundled_and_rejects_unknown():
    lam_r, trans_r = load_bandpass("cfht_megacam-r")
    assert lam_r.ndim == 1 and lam_r.size > 20
    assert 500.0 < lam_r[0] < 600.0 and 650.0 < lam_r[-1] < 760.0
    assert np.all(trans_r > 0.0)

    with pytest.raises(ValueError, match="unknown bandpass"):
        load_bandpass("nonexistent-filter-xyz")


def test_sed_photon_weights_conserves_flux_and_lam_eff_for_narrow_line():
    # Flat top-hat bandpass [500, 700] nm and a sharp Gaussian emission line placed
    # strictly between two coarse nodes (at 605 nm on a 5-node grid [500, 550, 600, 650, 700]).
    bp = (np.array([500.0, 700.0]), np.array([1.0, 1.0]))
    wave = np.linspace(450.0, 750.0, 6001)
    line_center = 605.0
    sed = 1.0 + 20.0 * np.exp(-0.5 * ((wave - line_center) / 0.5) ** 2)

    nodes, weights = sed_photon_weights(wave, sed, bp, n_lam=5)
    assert np.isclose(np.sum(weights), 1.0, atol=1e-14)
    assert np.all(weights >= 0.0)

    # Exact integral of lambda * f_lambda * T(lambda) on [500, 700]
    m = (wave >= 500.0) & (wave <= 700.0)
    lam_eff_exact = np.trapezoid(wave[m] ** 2 * sed[m], wave[m]) / np.trapezoid(wave[m] * sed[m], wave[m])
    lam_eff_quad = float(np.sum(weights * nodes))
    assert abs(lam_eff_quad - lam_eff_exact) < 1e-6

    # Redshifting shifts a spectral break into the band and moves lam_eff monotonically.
    step_sed = np.where(wave > 400.0, 1.0, 0.1)
    n0, w0 = sed_photon_weights(wave, step_sed, "cfht_megacam-r", n_lam=21, redshift=0.0)
    n1, w1 = sed_photon_weights(wave, step_sed, "cfht_megacam-r", n_lam=21, redshift=0.6)
    assert float(np.sum(w1 * n1)) > float(np.sum(w0 * n0)) + 5.0


def test_chromatic_moments_and_psf_match_galsim_chromatic_atmosphere():
    galsim = pytest.importorskip("galsim")

    bp_lam, bp_trans = load_bandpass("lsst2023-g")
    bp_gs = galsim.Bandpass(galsim.LookupTable(bp_lam, bp_trans, interpolant="linear"), "nm")
    lam_ref = 480.0
    fwhm_ref = 0.70
    z_deg = 40.0
    q_rad = np.radians(32.0)

    wave = np.linspace(300.0, 1000.0, 701)
    sed_blue = (wave / lam_ref) ** (-2.0)
    sed_red = (wave / lam_ref) ** (+2.0)

    for sed_arr in (sed_blue, sed_red):
        nodes, weights = sed_photon_weights(wave, sed_arr, (bp_lam, bp_trans), n_lam=25)
        psf_ours = sed_weighted_psf(
            nodes,
            weights,
            fwhm_ref_arcsec=fwhm_ref,
            lam_ref_nm=lam_ref,
            psf_beta=3.5,
            seeing_alpha=-0.2,
            zenith_deg=z_deg,
            parallactic_angles_rad=q_rad,
        )
        im_ours = psf_ours.drawImage(nx=65, ny=65, scale=0.1, method="no_pixel").array

        sed_gs = galsim.SED(galsim.LookupTable(wave, sed_arr, interpolant="linear"), "nm", "flambda")
        ca = galsim.ChromaticAtmosphere(
            galsim.Moffat(beta=3.5, fwhm=fwhm_ref),
            base_wavelength=lam_ref,
            alpha=-0.2,
            zenith_angle=z_deg * galsim.degrees,
            parallactic_angle=q_rad * galsim.radians,
        )
        im_gs = (ca * sed_gs).drawImage(bp_gs, nx=65, ny=65, scale=0.1, method="no_pixel").array
        im_gs /= float(im_gs.sum())
        im_ours /= float(im_ours.sum())

        max_rel = float(np.max(np.abs(im_ours - im_gs)) / np.max(im_gs))
        assert max_rel < 5e-4

        m_ours = galsim.hsm.FindAdaptiveMom(galsim.Image(im_ours, scale=0.1))
        m_gs = galsim.hsm.FindAdaptiveMom(galsim.Image(im_gs, scale=0.1))
        assert abs(m_ours.moments_centroid.x - m_gs.moments_centroid.x) * 0.1 < 5e-5
        assert abs(m_ours.moments_centroid.y - m_gs.moments_centroid.y) * 0.1 < 5e-5
        assert abs(m_ours.moments_sigma / m_gs.moments_sigma - 1.0) < 5e-4
        assert abs(m_ours.observed_shape.g1 - m_gs.observed_shape.g1) < 2e-4
        assert abs(m_ours.observed_shape.g2 - m_gs.observed_shape.g2) < 2e-4

    # Exact unweighted moment agreement on a Gaussian chromatic PSF (where tails vanish cleanly)
    nodes, weights = sed_photon_weights(wave, sed_blue, (bp_lam, bp_trans), n_lam=25)
    mom = chromatic_psf_moments(
        nodes,
        weights,
        fwhm_ref_arcsec=fwhm_ref,
        lam_ref_nm=lam_ref,
        seeing_alpha=-0.2,
        zenith_deg=z_deg,
        parallactic_angles_rad=q_rad,
        psf_beta=None,
    )
    assert isinstance(mom, ChromaticPsfMoments)
    psf_g = sed_weighted_psf(
        nodes,
        weights,
        fwhm_ref_arcsec=fwhm_ref,
        lam_ref_nm=lam_ref,
        psf_beta=None,
        seeing_alpha=-0.2,
        zenith_deg=z_deg,
        parallactic_angles_rad=q_rad,
    )
    im_g = psf_g.drawImage(nx=129, ny=129, scale=0.05, method="no_pixel").array
    cx, cy, t_img, g1_img, g2_img = _image_unweighted_moments(im_g, 0.05)
    t0 = 2.0 * (fwhm_ref / (2.0 * np.sqrt(2.0 * np.log(2.0)))) ** 2
    assert abs(cx - (-mom.dcr_mean_arcsec * np.sin(q_rad))) < 1e-5
    assert abs(cy - (+mom.dcr_mean_arcsec * np.cos(q_rad))) < 1e-5
    assert abs(t_img / t0 - mom.total_t_rel) < 1e-4
    assert abs(g1_img - mom.dcr_g1) < 1e-4
    assert abs(g2_img - mom.dcr_g2) < 1e-4

    # subtract_mean_dcr=True centres the PSF while preserving size and DCR ellipticity
    psf_centered = sed_weighted_psf(
        nodes,
        weights,
        fwhm_ref_arcsec=fwhm_ref,
        lam_ref_nm=lam_ref,
        psf_beta=None,
        seeing_alpha=-0.2,
        zenith_deg=z_deg,
        parallactic_angles_rad=q_rad,
        subtract_mean_dcr=True,
    )
    im_c = psf_centered.drawImage(nx=129, ny=129, scale=0.05, method="no_pixel").array
    cx_c, cy_c, t_c, g1_c, g2_c = _image_unweighted_moments(im_c, 0.05)
    assert abs(cx_c) < 1e-6 and abs(cy_c) < 1e-6
    assert abs(t_c - t_img) < 1e-5
    assert abs(g1_c - g1_img) < 1e-5 and abs(g2_c - g2_img) < 1e-5

    # Uniform multi-epoch parallactic angles cancel DCR ellipticity while keeping trace broadening
    angles = np.linspace(0.0, np.pi, 4, endpoint=False)
    mom_multi = chromatic_psf_moments(
        nodes,
        weights,
        fwhm_ref_arcsec=fwhm_ref,
        lam_ref_nm=lam_ref,
        seeing_alpha=-0.2,
        zenith_deg=z_deg,
        parallactic_angles_rad=angles,
        psf_beta=None,
    )
    assert abs(mom_multi.dcr_g1) < 1e-14 and abs(mom_multi.dcr_g2) < 1e-14
    assert np.isclose(mom_multi.total_t_rel, mom.total_t_rel, rtol=1e-14)
