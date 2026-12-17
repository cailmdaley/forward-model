"""Tests for dual-backend pixel stamp rendering (C++ GalSim vs JAX-GalSim)."""

from __future__ import annotations

import galsim
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.images import GalaxyParams, PsfSpec, render_batch, render_stamp

MEGAMCAM_SCALE = 0.187
PSF_SCALE = 0.187 * 0.7


@pytest.fixture(scope="module")
def megacam_psf_spec() -> PsfSpec:
    core = galsim.Moffat(beta=3.5, fwhm=0.65, flux=0.92).shear(g1=0.02, g2=-0.015)
    wing = galsim.Moffat(beta=2.2, fwhm=1.15, flux=0.08).shear(g1=-0.01, g2=0.01)
    arr = (core + wing).drawImage(nx=45, ny=45, scale=PSF_SCALE, method="no_pixel", dtype=np.float64).array
    arr = arr / arr.sum()
    return PsfSpec(kind="interpolated", image=arr, scale=PSF_SCALE, x_interpolant="lanczos3")


def _hsm_moments(arr: np.ndarray):
    im = galsim.ImageD(np.ascontiguousarray(arr, dtype=np.float64), scale=MEGAMCAM_SCALE)
    res = galsim.hsm.FindAdaptiveMom(im)
    return res.observed_shape.e1, res.observed_shape.e2, res.moments_sigma


@pytest.mark.parametrize(
    "params",
    [
        GalaxyParams(profile="point", flux=80.0, dx=0.22, dy=-0.17),
        GalaxyParams(profile="gaussian", flux=100.0, hlr=0.45, g1=0.14, g2=-0.09, mu=1.04, dx=0.31, dy=-0.24),
        GalaxyParams(profile="exponential", flux=100.0, hlr=0.55, g1=0.18, g2=-0.12, mu=1.06, dx=0.31, dy=-0.24),
        GalaxyParams(profile="spergel", flux=100.0, hlr=0.50, spergel_nu=-0.6, g1=0.15, g2=-0.10, mu=1.03, dx=-0.19, dy=0.27),
        GalaxyParams(profile="bdf_spergel", flux=100.0, hlr=0.65, bulge_hlr=0.30, bulge_frac=0.35, spergel_nu=-0.6, g1=0.18, g2=-0.12, mu=1.05, dx=0.25, dy=-0.20),
        GalaxyParams(profile="sersic", sersic_n=0.5, flux=100.0, hlr=0.45, g1=0.12, g2=0.08, mu=1.02, dx=0.15, dy=0.10),
        GalaxyParams(profile="sersic", sersic_n=1.0, flux=100.0, hlr=0.55, g1=-0.11, g2=0.16, mu=1.02, dx=-0.12, dy=0.30),
    ],
)
def test_dual_backend_agreement(params: GalaxyParams, megacam_psf_spec: PsfSpec):
    ref = render_stamp(params, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="galsim", fft_size=None)
    jgs_dyn = np.asarray(
        render_stamp(params, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="jax", fft_size=None)
    )
    jgs_fix = np.asarray(
        render_stamp(params, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="jax", fft_size=256)
    )

    peak = float(np.max(np.abs(ref)))
    assert np.max(np.abs(jgs_dyn - ref)) / peak < 2e-6
    assert np.max(np.abs(jgs_fix - ref)) / peak < 1e-5

    e1_r, e2_r, s_r = _hsm_moments(ref)
    e1_j, e2_j, s_j = _hsm_moments(jgs_fix)
    assert abs(e1_j - e1_r) < 1e-5
    assert abs(e2_j - e2_r) < 1e-5
    assert abs(s_j - s_r) / s_r < 1e-5


def test_stamp_profile_and_moffat_psf_agreement():
    stamp_arr = galsim.Sersic(n=2.2, half_light_radius=0.4, flux=1.0).drawImage(
        nx=41, ny=41, scale=0.05, method="no_pixel", dtype=np.float64
    ).array
    psf = PsfSpec(kind="moffat", fwhm=0.70, beta=3.5, g1=0.02, g2=-0.01)
    params = GalaxyParams(
        profile="stamp", stamp_image=stamp_arr, stamp_scale=0.05,
        flux=120.0, g1=0.10, g2=-0.07, mu=1.04, dx=0.20, dy=-0.15,
    )
    ref = render_stamp(params, psf, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="galsim", fft_size=256)
    jgs_im = np.asarray(render_stamp(params, psf, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="jax", fft_size=256))
    assert np.max(np.abs(jgs_im - ref)) / np.max(np.abs(ref)) < 1e-5


def test_render_batch_agreement(megacam_psf_spec: PsfSpec):
    rng = np.random.default_rng(42)
    n = 8
    cols = {
        "flux": rng.uniform(50.0, 150.0, size=n),
        "hlr": rng.uniform(0.3, 0.8, size=n),
        "g1": rng.uniform(-0.2, 0.2, size=n),
        "g2": rng.uniform(-0.2, 0.2, size=n),
        "mu": rng.uniform(0.96, 1.04, size=n),
        "dx": rng.uniform(-0.5, 0.5, size=n),
        "dy": rng.uniform(-0.5, 0.5, size=n),
        "bulge_frac": rng.uniform(0.1, 0.6, size=n),
        "bulge_hlr": rng.uniform(0.15, 0.4, size=n),
    }
    ref = render_batch("bdf_spergel", cols, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="galsim", fft_size=256)
    jgs_out = np.asarray(
        render_batch("bdf_spergel", cols, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="jax", fft_size=256)
    )
    assert jgs_out.shape == ref.shape == (n, 48, 48)
    rel_err = np.max(np.abs(jgs_out - ref)) / np.max(np.abs(ref))
    assert rel_err < 1e-5


def test_jax_backend_gradients_match_galsim_fd(megacam_psf_spec: PsfSpec):
    theta0 = jnp.array([0.15, -0.10, 100.0, 0.55, 0.25, -0.18], dtype=jnp.float64)

    def _draw_jax(theta):
        p = GalaxyParams(
            profile="exponential", g1=theta[0], g2=theta[1], flux=theta[2],
            hlr=theta[3], dx=theta[4], dy=theta[5], mu=1.03,
        )
        return render_stamp(p, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="jax", fft_size=128)

    jac_ad = np.asarray(jax.jit(jax.jacfwd(_draw_jax))(theta0))
    eps = [1e-6, 1e-6, 1e-4, 1e-6, 1e-6, 1e-6]
    theta_np = np.asarray(theta0)
    for k, h in enumerate(eps):
        tp, tm = theta_np.copy(), theta_np.copy()
        tp[k] += h
        tm[k] -= h
        im_p = render_stamp(
            GalaxyParams(profile="exponential", g1=tp[0], g2=tp[1], flux=tp[2], hlr=tp[3], dx=tp[4], dy=tp[5], mu=1.03),
            megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="galsim", fft_size=128,
        )
        im_m = render_stamp(
            GalaxyParams(profile="exponential", g1=tm[0], g2=tm[1], flux=tm[2], hlr=tm[3], dx=tm[4], dy=tm[5], mu=1.03),
            megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="galsim", fft_size=128,
        )
        fd = (im_p - im_m) / (2.0 * h)
        rel_l2 = np.linalg.norm(jac_ad[:, :, k] - fd) / np.linalg.norm(fd)
        assert rel_l2 < 1e-6, f"param {k} rel_l2={rel_l2}"


@pytest.mark.parametrize(
    "params",
    [
        GalaxyParams(profile="sersic", sersic_n=2.5, flux=100.0, hlr=0.5),
        GalaxyParams(profile="devaucouleurs", flux=100.0, hlr=0.5),
        GalaxyParams(profile="bdf", flux=100.0, hlr=0.6, bulge_hlr=0.3, bulge_frac=0.4),
    ],
)
def test_unsupported_profiles_raise_on_jax_but_work_on_galsim(params: GalaxyParams, megacam_psf_spec: PsfSpec):
    ref = render_stamp(params, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="galsim")
    assert ref.shape == (48, 48) and np.isfinite(ref).all() and ref.sum() > 0
    with pytest.raises(NotImplementedError):
        render_stamp(params, megacam_psf_spec, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="jax", fft_size=128)


@pytest.mark.parametrize(
    "psf",
    [
        PsfSpec(kind="kolmogorov", fwhm=0.7),
        PsfSpec(kind="airy", lam_over_diam=0.25),
    ],
)
def test_unsupported_psfs_raise_on_jax_but_work_on_galsim(psf: PsfSpec):
    params = GalaxyParams(profile="exponential", flux=100.0, hlr=0.5)
    ref = render_stamp(params, psf, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="galsim")
    assert ref.shape == (48, 48) and np.isfinite(ref).all() and ref.sum() > 0
    with pytest.raises(NotImplementedError):
        render_stamp(params, psf, nx=48, ny=48, scale=MEGAMCAM_SCALE, backend="jax", fft_size=128)
