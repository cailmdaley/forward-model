"""Unit tests for the pure-JAX `JointTransferEmulator` and local-blending features."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.contracts.transfer import (
    DetectionMode,
    LocalBlendMode,
    ShearResponseParams,
    TransferFunction,
)
from narcissus.contracts.truth import EllipticityType, Spin2Convention
from narcissus.transfer import (
    JointTransferEmulator,
    extract_local_blend_features,
    fit_shear_response_paired,
    fit_transfer_emulator,
)


def _make_synthetic_balrog_sample(seed: int = 0, n_obj: int = 2500):
    rng = np.random.default_rng(seed)
    # Clustered positions in a 0.25 deg^2 patch (Gaussian clusters + uniform background)
    n_cl = n_obj // 2
    n_bg = n_obj - n_cl
    n_centers = 40
    ra_c = rng.uniform(253.0, 253.5, size=n_centers)
    dec_c = rng.uniform(24.5, 25.0, size=n_centers)
    cid = rng.integers(0, n_centers, size=n_cl)
    ra = np.concatenate(
        [
            ra_c[cid] + rng.normal(0.0, 4.0 / 3600.0, size=n_cl),
            rng.uniform(253.0, 253.5, size=n_bg),
        ]
    )
    dec = np.concatenate(
        [
            dec_c[cid] + rng.normal(0.0, 4.0 / 3600.0, size=n_cl),
            rng.uniform(24.5, 25.0, size=n_bg),
        ]
    )

    flux_r = np.exp(rng.normal(np.log(8.0), 0.9, size=n_obj)).astype(np.float32)
    hlr = np.exp(rng.normal(np.log(0.35), 0.35, size=n_obj)).astype(np.float32)
    seeing = rng.uniform(0.55, 0.95, size=n_obj).astype(np.float32)
    sky_bg = rng.normal(0.0, 1.0, size=n_obj).astype(np.float32)
    ebv = rng.uniform(0.01, 0.08, size=n_obj).astype(np.float32)
    psf_e1 = rng.normal(0.0, 0.02, size=n_obj).astype(np.float32)
    psf_e2 = rng.normal(0.0, 0.02, size=n_obj).astype(np.float32)

    local_blend = extract_local_blend_features(ra, dec, flux_r, radius_arcsec=5.0)
    nb_sb = np.asarray(local_blend.neighbor_sb, dtype=np.float64)

    # True non-Gaussian Balrog detection & photometry response with crowding suppression
    nom_err = np.sqrt(0.25**2 + (0.05 * flux_r) ** 2)
    snr_true = flux_r / nom_err
    logit = (
        3.2 * (np.log10(np.maximum(snr_true, 0.5)) - np.log10(6.5))
        - 0.7 * (seeing - 0.70)
        - 0.45 * np.log1p(nb_sb)
    )
    p_det_true = 1.0 / (1.0 + np.exp(-logit))
    detected = (rng.uniform(size=n_obj) < p_det_true).astype(np.float32)

    # Non-Gaussian blending flux boost + skew
    blend_boost = 0.25 * np.log1p(nb_sb)
    obs_flux = (
        flux_r + (blend_boost + rng.normal(0.0, 1.0, size=n_obj)) * nom_err
    ).astype(np.float32)
    obs_flux_err = (nom_err * np.exp(rng.normal(0.0, 0.12, size=n_obj))).astype(np.float32)
    psf_hlr = 0.5 * seeing
    obs_hlr = (
        np.sqrt(hlr**2 + psf_hlr**2) * np.exp(0.05 * np.log1p(nb_sb) + rng.normal(0.0, 0.08, size=n_obj))
    ).astype(np.float32)

    truth = {
        "ra": jnp.asarray(ra),
        "dec": jnp.asarray(dec),
        "flux_cfis_megacam_r": jnp.asarray(flux_r),
        "hlr": jnp.asarray(hlr),
        "gamma1": jnp.zeros(n_obj, dtype=jnp.float32),
        "gamma2": jnp.zeros(n_obj, dtype=jnp.float32),
        "kappa": jnp.zeros(n_obj, dtype=jnp.float32),
    }
    sky = {
        "seeing_fwhm": jnp.asarray(seeing),
        "sky_bg": jnp.asarray(sky_bg),
        "ebv_dust": jnp.asarray(ebv),
        "psf_e1": jnp.asarray(psf_e1),
        "psf_e2": jnp.asarray(psf_e2),
    }
    return truth, sky, local_blend, detected, p_det_true, obs_flux, obs_flux_err, obs_hlr


def test_local_blend_features_pair_geometry() -> None:
    ra = np.array([10.0, 10.0 + 2.0 / 3600.0, 11.0])
    dec = np.array([0.0, 0.0, 0.0])
    flux = np.array([10.0, 20.0, 15.0])
    feat = extract_local_blend_features(ra, dec, flux, radius_arcsec=5.0, soft_arcsec=0.5)
    np.testing.assert_allclose(float(feat.d1_arcsec[0]), 2.0, atol=1e-2)
    np.testing.assert_allclose(float(feat.flux_ratio_1[0]), 2.0, rtol=1e-4)
    np.testing.assert_allclose(float(feat.d1_arcsec[2]), 5.0, atol=1e-4)
    np.testing.assert_allclose(float(feat.neighbor_sb[2]), 0.0, atol=1e-6)
    assert float(feat.neighbor_sb[0]) > float(feat.neighbor_sb[1])


def test_fit_shear_response_paired_recovers_truth() -> None:
    rng = np.random.default_rng(123)
    n = 10_000
    m_true, c1_true, c2_true, alpha_true, sig_true = -0.024, 0.0012, -0.0008, 0.035, 0.26
    dg = 0.02
    psf_e1 = rng.normal(0.0, 0.025, size=n)
    psf_e2 = rng.normal(0.0, 0.025, size=n)
    noise1 = rng.normal(0.0, sig_true, size=n)
    noise2 = rng.normal(0.0, sig_true, size=n)

    e1_p = (1.0 + m_true) * (+dg) + c1_true + alpha_true * psf_e1 + noise1
    e1_m = (1.0 + m_true) * (-dg) + c1_true + alpha_true * psf_e1 + noise1
    e2_p = (1.0 + m_true) * (+dg) + c2_true + alpha_true * psf_e2 + noise2
    e2_m = (1.0 + m_true) * (-dg) + c2_true + alpha_true * psf_e2 + noise2

    sr = fit_shear_response_paired(
        e1_p, e1_m, dg1=dg, e2_p=e2_p, e2_m=e2_m, dg2=dg, psf_e1=psf_e1, psf_e2=psf_e2
    )
    np.testing.assert_allclose(float(sr.m), m_true, atol=1e-6)
    np.testing.assert_allclose(float(sr.alpha_psf), alpha_true, atol=0.10)
    np.testing.assert_allclose(float(sr.shape_noise_sigma), sig_true, atol=0.01)


def test_joint_transfer_emulator_protocol_grad_and_roundtrip(tmp_path: Path) -> None:
    truth, sky, lb, det, p_true, obs_f, obs_fe, obs_h = _make_synthetic_balrog_sample(seed=7, n_obj=2000)
    sr = ShearResponseParams(
        m=jnp.asarray(-0.02, dtype=jnp.float32),
        c1=jnp.asarray(1e-3, dtype=jnp.float32),
        c2=jnp.asarray(-5e-4, dtype=jnp.float32),
        alpha_psf=jnp.asarray(0.03, dtype=jnp.float32),
        shape_noise_sigma=jnp.asarray(0.25, dtype=jnp.float32),
        spin2=Spin2Convention.IAU,
    )
    emu, hist = fit_transfer_emulator(
        truth,
        sky,
        det,
        obs_f,
        obs_fe,
        obs_h,
        bands=("cfis_megacam_r",),
        shear_response=sr,
        local_blend=lb,
        local_blend_mode=LocalBlendMode.KDTREE_5ARCSEC,
        key=jax.random.PRNGKey(0),
        pdet_steps=200,
        flow_steps=200,
        batch_size=256,
    )
    assert isinstance(emu, TransferFunction)
    assert hist["pdet_bce"][-1] < hist["pdet_bce"][0]

    # Check P_det calibration on held-out sample
    t_val, s_val, lb_val, _, p_val_true, _, _, _ = _make_synthetic_balrog_sample(seed=99, n_obj=1000)
    p_pred = np.asarray(emu.detection_prob(t_val, s_val, local_blend=lb_val))
    assert np.corrcoef(p_pred, p_val_true)[0, 1] > 0.90
    assert abs(float(np.mean(p_pred) - np.mean(p_val_true))) < 0.04

    # Check differentiability in EXPECTED_WEIGHT mode
    def total_weight(flux_scale):
        t_mod = dict(t_val)
        t_mod["flux_cfis_megacam_r"] = t_val["flux_cfis_megacam_r"] * flux_scale
        out = emu.apply(t_mod, s_val, local_blend=lb_val, detection_mode=DetectionMode.EXPECTED_WEIGHT)
        return jnp.mean(out.weight)

    grad_w = float(jax.grad(total_weight)(jnp.asarray(1.0, dtype=jnp.float32)))
    assert np.isfinite(grad_w) and grad_w > 0.0

    # Check BERNOULLI mode + JSON roundtrip
    out_b = emu.apply(
        t_val, s_val, key=jax.random.PRNGKey(42), local_blend=lb_val, detection_mode=DetectionMode.BERNOULLI
    )
    assert out_b.detected is not None
    assert out_b.flux.shape == (1000, 1)

    save_path = tmp_path / "transfer_emu.json"
    emu.save(save_path)
    reloaded = JointTransferEmulator.load(save_path)
    p_rel = np.asarray(reloaded.detection_prob(t_val, s_val, local_blend=lb_val))
    np.testing.assert_allclose(p_rel, p_pred, atol=1e-6)
