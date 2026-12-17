"""End-to-end and property tests for `narcissus.recipes` (`cmb_lensing` and `shear`)."""

from __future__ import annotations

import math

import ducc0
import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import numpyro.distributions as dist

from narcissus.cosmology import spectra, theory
from narcissus.fields import cmb, lognormal, sht
from narcissus.recipes import cmb_lensing, shear

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Shared test builders (small enough for a laptop CPU)
# ---------------------------------------------------------------------------


def _smooth_mask(nside: int, dec_cut_deg: float = -20.0, width_deg: float = 15.0) -> np.ndarray:
    """Smooth apodized footprint mask on HEALPix RING pixels."""
    hpx = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = hpx.pix2ang(np.arange(sht.nside2npix(nside)))
    dec = 90.0 - np.degrees(ang[:, 0])
    t = np.clip((dec - dec_cut_deg) / width_deg, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


def _cmb_cond(
    *,
    nside: int = 16,
    lmax: int = 24,
    n_shells: int = 4,
    matter_model: str = "lognormal",
    include_tail: bool = True,
    noise_sigma: float = 0.02,
    mask: np.ndarray | None = None,
) -> dict:
    zb = np.linspace(0.0, 2.0, n_shells + 2)
    shells = theory.linear_windows(zb)
    if mask is None:
        mask = _smooth_mask(nside)
    ell_edges = np.linspace(2, lmax + 1, 4, dtype=np.int64)
    return {
        "shells": shells,
        "nside": nside,
        "lmax": lmax,
        "mask": jnp.asarray(mask, dtype=jnp.float64),
        "noise_sigma": noise_sigma,
        "ell_edges": ell_edges,
        "matter_model": matter_model,
        "include_tail": include_tail,
        "cosmo_fixed": dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06),
        "shell_cls_method": "limber",
        "map2alm_niter": 0,
    }


def _shear_cond(
    *,
    nside: int = 16,
    lmax: int = 24,
    n_shells: int = 5,
    n_bins: int = 2,
    gal_per_pixel: int = 1,
    matter_model: str = "lognormal",
    reduced_shear: bool = True,
    composition: str = "seitz_schneider",
    sigma_e: float = 0.25,
    sigma_meas: float = 0.02,
    response: float = 0.85,
    full_sky: bool = False,
    seed: int = 0,
) -> dict:
    cosmo_fid = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
    zb = theory.distance_grid(cosmo_fid, 0.0, 1.8, num=n_shells + 1)
    shells = theory.linear_windows(zb)
    z_nz = np.linspace(0.02, 1.75, 120)
    centers = np.linspace(0.55, 1.05, n_bins)
    nz = np.stack([np.exp(-0.5 * ((z_nz - z0) / 0.16) ** 2) for z0 in centers], axis=0)

    npix = sht.nside2npix(nside)
    hpx = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = hpx.pix2ang(np.arange(npix))
    dec_pix = 90.0 - np.degrees(ang[:, 0])
    ra_pix = np.degrees(ang[:, 1])

    if full_sky:
        sel_pix = np.arange(npix)
    else:
        sel_pix = np.flatnonzero(dec_pix > -25.0)

    rng = np.random.default_rng(seed)
    ra_list, dec_list, bin_list = [], [], []
    for b in range(n_bins):
        idx = np.repeat(sel_pix, gal_per_pixel)
        # Small jitter when gal_per_pixel > 1 keeps galaxies inside the footprint
        ra_b = ra_pix[idx]
        dec_b = dec_pix[idx]
        if gal_per_pixel > 1:
            ra_b = np.mod(ra_b + rng.normal(0.0, 0.05, idx.size), 360.0)
            dec_b = np.clip(dec_b + rng.normal(0.0, 0.05, idx.size), -89.5, 89.5)
        ra_list.append(ra_b)
        dec_list.append(dec_b)
        bin_list.append(np.full(idx.size, b, dtype=np.int64))

    ell_edges = np.linspace(2, lmax + 1, 4, dtype=np.int64)
    return {
        "shells": shells,
        "z_nz": z_nz,
        "nz": nz,
        "nside": nside,
        "lmax": lmax,
        "ra": np.concatenate(ra_list),
        "dec": np.concatenate(dec_list),
        "tomo_bin": np.concatenate(bin_list),
        "ell_edges": ell_edges,
        "sigma_e": sigma_e,
        "sigma_meas": sigma_meas,
        "response": response,
        "matter_model": matter_model,
        "reduced_shear": reduced_shear,
        "composition": composition,
        "cosmo_fixed": dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06),
        "shell_cls_method": "limber",
        "kappa_niter": 1,
        "kappa_weights": "uniform",
        "map2alm_niter": 0,
    }


def _spin0_coupled_cl(cl: np.ndarray, mask: np.ndarray, lmax: int) -> np.ndarray:
    """Exact spin-0 MASTER pseudo-C_l expectation M @ C_l via padded Legendre transforms."""
    n_ext = 2 * lmax + 1
    w_alm = sht.map2alm(jnp.asarray(mask, dtype=jnp.float64), lmax, spin=0, niter=3)
    w_cl = np.asarray(sht.alm2cl(w_alm, lmax=lmax))
    c_pad = jnp.asarray(np.pad(cl[: lmax + 1], (0, n_ext - (lmax + 1))))
    w_pad = jnp.asarray(np.pad(w_cl, (0, n_ext - (lmax + 1))))
    xi = lognormal.cl2corr(c_pad) * lognormal.cl2corr(w_pad)
    return np.asarray(lognormal.corr2cl(xi)[: lmax + 1])


def _spin2_coupled_ee(cl_ee: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, lmax: int) -> np.ndarray:
    """Exact spin-2 MASTER E-mode pseudo-C_l expectation (pure-E input) via Wigner-d transforms."""
    alm_a = sht.map2alm(jnp.asarray(mask_a, dtype=jnp.float64), lmax, spin=0, niter=3)
    alm_b = sht.map2alm(jnp.asarray(mask_b, dtype=jnp.float64), lmax, spin=0, niter=3)
    w_ab = np.asarray(sht.alm2cl(alm_a, alm_b, lmax=lmax))
    c = np.asarray(cl_ee[: lmax + 1], dtype=np.float64)
    c[:2] = 0.0
    m_plus = cmb._wigner_conv(c, w_ab, 2, 2, 0, 0, lmax)
    m_minus = cmb._wigner_conv(c, w_ab, 2, -2, 0, 0, lmax)
    out = 0.5 * (m_plus + m_minus)
    out[:2] = 0.0
    return out


# ---------------------------------------------------------------------------
# 1. jax.eval_shape of the full trace
# ---------------------------------------------------------------------------


def test_cmb_lensing_eval_shape():
    cond = _cmb_cond(nside=16, lmax=24, n_shells=4)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
    latents = cmb_lensing.draw_latents(jax.random.key(0), cond)

    shapes = jax.eval_shape(lambda th, z: cmb_lensing.simulate(th, z, cond), theta, latents)
    npix = sht.nside2npix(16)
    assert set(shapes) == {"f", "f_hat", "d"}
    assert shapes["f"]["delta"].shape == (4, npix)
    assert shapes["f"]["kappa"].shape == (npix,)
    assert shapes["f_hat"].shape == (npix,)
    assert shapes["d"].shape == (3,)

    lp_shape = jax.eval_shape(
        lambda th, z: cmb_lensing.log_density(th, z, jnp.zeros(npix), cond), theta, latents
    )
    assert lp_shape.shape == ()


def test_shear_eval_shape_and_observe_slot():
    cond = _shear_cond(nside=16, lmax=24, n_shells=4, n_bins=2)
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.5),
        "m": jnp.asarray([0.01, -0.02]),
        "dz": jnp.asarray([0.01, -0.01]),
    }
    latents = shear.draw_latents(jax.random.key(1), cond)
    n_gal = cond["ra"].shape[0]
    npix = sht.nside2npix(16)
    nalm = sht.nalm(24)

    shapes = jax.eval_shape(lambda th, z: shear.simulate(th, z, cond), theta, latents)
    assert set(shapes) == {"f", "c", "c_hat", "f_hat", "d"}
    assert shapes["f"]["delta"].shape == (4, npix)
    assert shapes["f"]["kappa"].shape == (2, npix)
    assert shapes["f"]["kappa_ia"].shape == (2, npix)
    assert shapes["f"]["shear_alm"].shape == (2, 2, nalm)
    assert all(v.shape == (n_gal,) for v in shapes["c"].values())
    assert all(v.shape == (n_gal,) for v in shapes["c_hat"].values())
    assert "weight" in shapes["c_hat"]
    assert shapes["f_hat"].shape == (2, 2, npix)
    assert shapes["d"].shape == (3, 3)

    lp_shape = jax.eval_shape(
        lambda th, z: shear.log_density(th, z, jnp.zeros((2, 2, npix)), cond), theta, latents
    )
    assert lp_shape.shape == ()

    # Custom observe slot with the spec signature observe(c, cond, latents) -> c_hat
    called = []

    def custom_observe(c, obs_cond, z_obs):
        called.append(True)
        out = shear.default_observe(c, obs_cond, z_obs)
        return {**out, "weight": out["weight"] * 0.5}

    cond_custom = {**cond, "observe": custom_observe}
    trace = jax.jit(lambda th, z: shear.simulate(th, z, cond_custom))(theta, latents)
    assert called == [True]
    assert trace["c_hat"]["weight"].shape == (n_gal,)


# ---------------------------------------------------------------------------
# 2. check_grads of log_density and d with respect to theta and latents
# ---------------------------------------------------------------------------


def test_cmb_lensing_check_grads():
    cond = _cmb_cond(nside=8, lmax=10, n_shells=3, include_tail=True)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
    latents = cmb_lensing.draw_latents(jax.random.key(2), cond)
    data = jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond)["f_hat"])(theta, latents)

    # Check d w.r.t. theta and all latents
    check_grads(
        jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond)["d"]),
        (theta, latents),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-6,
    )

    # Check log_density w.r.t. theta and field latents (matter + tail)
    field_latents = {"matter": latents["matter"], "tail": latents["tail"]}
    check_grads(
        jax.jit(lambda th, z: cmb_lensing.log_density(th, z, data, cond)),
        (theta, field_latents),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-5,
    )


def test_shear_check_grads():
    cond = _shear_cond(
        nside=8, lmax=10, n_shells=3, n_bins=2, gal_per_pixel=1, sigma_e=0.2, sigma_meas=0.02
    )
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.6),
        "m": jnp.asarray([0.02, -0.01]),
        "dz": jnp.asarray([0.01, -0.015]),
    }
    latents = shear.draw_latents(jax.random.key(3), cond)
    data = jax.jit(lambda th, z: shear.simulate(th, z, cond)["f_hat"])(theta, latents)

    # Check d w.r.t. theta and latents (matter, e_mod, rotation, observe)
    check_grads(
        jax.jit(lambda th, z: shear.simulate(th, z, cond)["d"]),
        (theta, latents),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-6,
    )

    # Check log_density w.r.t. theta and matter latents
    check_grads(
        jax.jit(lambda th, z: shear.log_density(th, {"matter": z}, data, cond)),
        (theta, latents["matter"]),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 3. jax.linear_transpose adjoint identity (Gaussian shells)
# ---------------------------------------------------------------------------


def test_cmb_lensing_linear_transpose_adjoint():
    cond = _cmb_cond(nside=16, lmax=20, n_shells=4, matter_model="gaussian", include_tail=False)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
    latents = cmb_lensing.draw_latents(jax.random.key(4), cond)
    zero_noise = jnp.zeros_like(latents["noise"])

    @jax.jit
    def forward(z_matter):
        return cmb_lensing.simulate(
            theta, {"matter": z_matter, "noise": zero_noise}, cond
        )["f_hat"]

    x = latents["matter"]
    y = jax.random.normal(jax.random.key(5), (sht.nside2npix(16),), dtype=jnp.float64)
    ax = forward(x)
    (aty,) = jax.linear_transpose(forward, x)(y)

    lhs = float(jnp.vdot(ax, y))
    rhs = float(jnp.vdot(x, aty))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-14)


def test_shear_linear_transpose_adjoint():
    cond = _shear_cond(
        nside=8,
        lmax=12,
        n_shells=3,
        n_bins=2,
        matter_model="gaussian",
        reduced_shear=False,
        composition="linear",
        sigma_e=0.0,
        sigma_meas=0.0,
    )
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.7),
        "m": jnp.asarray([0.02, -0.03]),
        "dz": jnp.asarray([0.0, 0.0]),
    }
    latents = shear.draw_latents(jax.random.key(6), cond)
    zero_obs = jnp.zeros_like(latents["observe"])

    @jax.jit
    def forward(z_matter):
        return shear.simulate(
            theta,
            {
                "matter": z_matter,
                "e_mod": latents["e_mod"],
                "rotation": latents["rotation"],
                "observe": zero_obs,
            },
            cond,
        )["f_hat"]

    x = latents["matter"]
    y = jax.random.normal(jax.random.key(7), (2, 2, sht.nside2npix(8)), dtype=jnp.float64)
    ax = forward(x)
    (aty,) = jax.linear_transpose(forward, x)(y)

    lhs = float(jnp.vdot(ax, y))
    rhs = float(jnp.vdot(x, aty))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 4. Ensemble mean of d against cosmology.spectra theory (with chi-square)
# ---------------------------------------------------------------------------


def test_cmb_lensing_ensemble_mean_vs_theory():
    nside, lmax = 32, 48
    mask = _smooth_mask(nside, dec_cut_deg=-25.0, width_deg=20.0)
    noise_sigma = 0.015
    cond = _cmb_cond(
        nside=nside,
        lmax=lmax,
        n_shells=6,
        matter_model="lognormal",
        include_tail=True,
        noise_sigma=noise_sigma,
        mask=mask,
    )
    cond["ell_edges"] = np.array([4, 12, 20, 30, 40, 48], dtype=np.int64)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}

    sim_jit = jax.jit(lambda z: cmb_lensing.simulate(theta, z, cond)["d"])
    n_sims = 64
    keys = jax.random.split(jax.random.key(10), n_sims)
    draws = np.stack([np.asarray(sim_jit(cmb_lensing.draw_latents(k, cond))) for k in keys])

    # Theory from cosmology.spectra through the exact mask coupling + pixel noise + bandpowers
    cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
    cl_th = np.asarray(
        spectra.angular_cls(
            cosmo, [spectra.CMBLensing()], np.arange(lmax + 1), theory.nonlinear_matter_power, ell_limber=-1
        )[0, 0]
    )
    cl_coupled = _spin0_coupled_cl(cl_th, mask, lmax)
    npix = sht.nside2npix(nside)
    noise_cl = (4.0 * math.pi / npix**2) * float(np.sum((mask * noise_sigma) ** 2))
    bp_win = spectra.bandpower_windows(cond["ell_edges"], lmax)
    d_theory = bp_win @ (cl_coupled + noise_cl)

    mean = draws.mean(axis=0)
    cov_mean = np.cov(draws, rowvar=False) / n_sims
    diff = mean - d_theory
    chi2 = float(diff @ np.linalg.solve(cov_mean, diff))
    dof = d_theory.size
    assert chi2 / dof < 3.0, f"CMB lensing chi2/dof={chi2 / dof:.2f}, mean={mean}, theory={d_theory}"


def test_shear_ensemble_mean_vs_theory():
    nside, lmax = 32, 40
    n_bins = 2
    cond = _shear_cond(
        nside=nside,
        lmax=lmax,
        n_shells=14,
        n_bins=n_bins,
        gal_per_pixel=1,
        matter_model="lognormal",
        reduced_shear=False,
        composition="linear",
        sigma_e=0.002,
        sigma_meas=0.0005,
        response=0.85,
        full_sky=False,
        seed=11,
    )
    cond["ell_edges"] = np.array([4, 12, 20, 28, 36], dtype=np.int64)
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.8),
        "m": jnp.asarray([0.03, -0.02]),
        "dz": jnp.asarray([0.02, -0.015]),
    }

    sim_jit = jax.jit(lambda z: shear.simulate(theta, z, cond)["d"])
    n_sims = 48
    keys = jax.random.split(jax.random.key(12), n_sims)
    draws = np.stack([np.asarray(sim_jit(shear.draw_latents(k, cond))) for k in keys])

    # Build the exact pixel-weight mask per bin and theory from cosmology.spectra
    cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
    nz_shifted = spectra.shift_stretch_nz(
        jnp.asarray(cond["z_nz"]), jnp.asarray(cond["nz"]), shift=theta["dz"]
    )
    cl_th = np.asarray(
        spectra.angular_cls(
            cosmo,
            [spectra.WeakLensing(z=jnp.asarray(cond["z_nz"]), nz=nz_shifted, a1=theta["a_ia"])],
            np.arange(lmax + 1),
            theory.nonlinear_matter_power,
            ell_limber=-1,
        )
    )
    m_np = np.asarray(theta["m"])
    npix = sht.nside2npix(nside)
    pix = shear._galaxy_pixels(cond)
    tomo_bin = np.asarray(cond["tomo_bin"])
    bp_win = spectra.bandpower_windows(cond["ell_edges"], lmax)

    masks = []
    noise_cls = []
    for b in range(n_bins):
        sel = tomo_bin == b
        w_map = np.bincount(pix[sel], minlength=npix).astype(np.float64)
        w_mean = w_map.sum() / npix
        masks.append(w_map / w_mean)
        # Shape + measurement noise variance per galaxy, divided by R^2 * w_mean^2
        gal_var = cond["sigma_e"] ** 2 + cond["sigma_meas"] ** 2
        v_pix = (w_map * gal_var) / (cond["response"] * w_mean) ** 2
        noise_cls.append((4.0 * math.pi / npix**2) * float(np.sum(v_pix)))

    d_theory_rows = []
    for a in range(n_bins):
        for b in range(a, n_bins):
            cl_ab = (1.0 + m_np[a]) * (1.0 + m_np[b]) * cl_th[a, b]
            coupled = _spin2_coupled_ee(cl_ab, masks[a], masks[b], lmax)
            if a == b:
                coupled = coupled + noise_cls[a]
            d_theory_rows.append(bp_win @ coupled)
    d_theory = np.stack(d_theory_rows, axis=0)

    mean_flat = draws.mean(axis=0).ravel()
    th_flat = d_theory.ravel()
    draws_flat = draws.reshape(n_sims, -1)
    # Use diagonal variance of the mean across bandpowers (covariance of 12 modes from 48 sims is noisy)
    var_mean = draws_flat.var(axis=0, ddof=1) / n_sims
    chi2 = float(np.sum((mean_flat - th_flat) ** 2 / var_mean))
    dof = th_flat.size
    assert chi2 / dof < 3.0, f"Shear chi2/dof={chi2 / dof:.2f}, mean={mean_flat}, theory={th_flat}"


# ---------------------------------------------------------------------------
# 5. Field-level parameter recovery for CMB lensing (HMC on log_density)
# ---------------------------------------------------------------------------


def test_cmb_lensing_field_level_parameter_recovery():
    """Sample (sigma_8, latents['matter']) at field level with HMC and recover true sigma_8."""
    nside, lmax, n_shells = 16, 16, 3
    mask = (np.asarray(_smooth_mask(nside, dec_cut_deg=-20.0, width_deg=1.0)) > 0.5).astype(np.float64)
    # Noise gives mode S/N ~ 5 across ell <= 16 so both sigma_8 and kappa are well constrained
    cond = _cmb_cond(
        nside=nside,
        lmax=lmax,
        n_shells=n_shells,
        matter_model="lognormal",
        include_tail=False,
        noise_sigma=0.003,
        mask=mask,
    )
    cond["priors"] = {
        "omega_m": dist.Normal(0.315, 0.05),
        "sigma_8": dist.Normal(0.80, 0.15),
    }

    sigma8_true = 0.86
    theta_true = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(sigma8_true)}
    z_true = cmb_lensing.draw_latents(jax.random.key(0), cond)
    trace_true = cmb_lensing.simulate(theta_true, z_true, cond)
    data = trace_true["f_hat"]

    # Joint target over unconstrained (sigma_8, z_matter); omega_m fixed
    def log_post(q):
        s8, z_m = q
        return cmb_lensing.log_density(
            {"omega_m": jnp.asarray(0.315), "sigma_8": s8},
            {"matter": z_m},
            data,
            cond,
        )

    val_and_grad = jax.jit(jax.value_and_grad(log_post))

    step_s8 = 0.03
    step_z = 0.14
    n_leapfrog = 10

    @jax.jit
    def hmc_step(state, key):
        q, lp, g = state
        s8, z_m = q
        k_p1, k_p2, k_u = jax.random.split(key, 3)
        p_s8 = jax.random.normal(k_p1, (), dtype=jnp.float64)
        p_z = jax.random.normal(k_p2, z_m.shape, dtype=jnp.float64)
        kin0 = 0.5 * (p_s8 * p_s8 + jnp.sum(p_z * p_z))

        p_s8_c = p_s8 + 0.5 * step_s8 * g[0]
        p_z_c = p_z + 0.5 * step_z * g[1]
        s8_c, z_c = s8, z_m

        def leapfrog(carry, _):
            s8_i, z_i, ps_i, pz_i = carry
            s8_n = s8_i + step_s8 * ps_i
            z_n = z_i + step_z * pz_i
            _, (gs_n, gz_n) = val_and_grad((s8_n, z_n))
            ps_n = ps_i + step_s8 * gs_n
            pz_n = pz_i + step_z * gz_n
            return (s8_n, z_n, ps_n, pz_n), None

        (s8_c, z_c, p_s8_c, p_z_c), _ = jax.lax.scan(
            leapfrog, (s8_c, z_c, p_s8_c, p_z_c), None, length=n_leapfrog - 1
        )
        s8_c = s8_c + step_s8 * p_s8_c
        z_c = z_c + step_z * p_z_c
        lp_new, g_new = val_and_grad((s8_c, z_c))
        p_s8_c = p_s8_c + 0.5 * step_s8 * g_new[0]
        p_z_c = p_z_c + 0.5 * step_z * g_new[1]

        kin1 = 0.5 * (p_s8_c * p_s8_c + jnp.sum(p_z_c * p_z_c))
        log_alpha = (lp_new - kin1) - (lp - kin0)
        accept = jnp.isfinite(log_alpha) & (jnp.log(jax.random.uniform(k_u)) < log_alpha)
        q_next = (jnp.where(accept, s8_c, s8), jnp.where(accept, z_c, z_m))
        lp_next = jnp.where(accept, lp_new, lp)
        g_next = (jnp.where(accept, g_new[0], g[0]), jnp.where(accept, g_new[1], g[1]))
        return (q_next, lp_next, g_next), (q_next[0], q_next[1], accept)

    # Start away from truth to verify burn-in and recovery
    q0 = (jnp.asarray(0.70), jnp.zeros_like(z_true["matter"]))
    lp0, g0 = val_and_grad(q0)
    keys = jax.random.split(jax.random.key(99), 200)
    _, (s8_chain, z_chain, accepts) = jax.lax.scan(hmc_step, (q0, lp0, g0), keys)

    burn = 60
    s8_post = np.asarray(s8_chain[burn:])
    acc_rate = float(np.mean(accepts[burn:]))
    mean_s8 = float(np.mean(s8_post))
    std_s8 = float(np.std(s8_post, ddof=1))

    assert acc_rate > 0.5, f"Low HMC acceptance rate: {acc_rate:.2f}"
    assert std_s8 < 0.10, f"Posterior did not tighten over prior (0.15): std={std_s8:.4f}"
    assert abs(mean_s8 - sigma8_true) < 2.0 * std_s8, (
        f"True sigma_8={sigma8_true} outside posterior {mean_s8:.4f} +/- {std_s8:.4f}"
    )

    # Posterior-mean kappa map correlates strongly with the true kappa on the mask
    zero_noise = jnp.zeros_like(z_true["noise"])
    sim_kappa = jax.jit(
        lambda s8, zm: cmb_lensing.simulate(
            {"omega_m": jnp.asarray(0.315), "sigma_8": s8},
            {"matter": zm, "noise": zero_noise},
            cond,
        )["f"]["kappa"]
    )
    kappa_draws = np.stack([np.asarray(sim_kappa(s8_chain[i], z_chain[i])) for i in range(burn, 200, 4)])
    kappa_mean = kappa_draws.mean(axis=0)
    kappa_true = np.asarray(trace_true["f"]["kappa"])
    obs = mask > 0.5
    corr = float(np.corrcoef(kappa_mean[obs], kappa_true[obs])[0, 1])
    assert corr > 0.7, f"Reconstructed kappa correlation with truth too low: r={corr:.3f}"
