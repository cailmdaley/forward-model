"""Tests for differentiable 1-loop EFTofLSS nonlinear galaxy bias (`narcissus.eft`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus import eft
from narcissus.cosmology import theory

jax.config.update("jax_enable_x64", True)


def _gaussian_windows(z_centers: list[float], sigma_z: float = 0.04, n_z: int = 81):
    windows = []
    for zc in z_centers:
        za = np.linspace(max(0.01, zc - 4.0 * sigma_z), zc + 4.0 * sigma_z, n_z)
        wa = np.exp(-0.5 * ((za - zc) / sigma_z) ** 2)
        wa /= np.trapezoid(wa, za)
        windows.append(theory.RadialWindow(za=za, wa=wa, zeff=zc))
    return windows


def test_one_loop_engine_scaling_and_computer():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    eng = eft.default_one_loop_engine()
    k_mpc = eng.k_j * cosmo.h
    P_lin = theory.linear_matter_power(cosmo, k_mpc, jnp.array([0.0]), matter_type="cb")[0] * (cosmo.h**3)

    out1 = eng(P_lin)
    out2 = eng(2.0 * P_lin)
    # 1-loop integrals are strictly quadratic in P_lin
    for key in ("P_1loop", "Pd1d2", "Pd2d2", "Pd1s2", "Pd2s2", "Ps2s2", "sig3nl", "sig4"):
        np.testing.assert_allclose(np.asarray(out2[key]), 4.0 * np.asarray(out1[key]), rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(np.asarray(out2["Ps"]), 2.0 * np.asarray(out1["Ps"]), rtol=1e-12, atol=1e-18)

    # Drop-in cloelib loop computer on an arbitrary k_h grid
    comp = eft.JaxNonlinearBiasLoopComputer(eng)
    k_sub = jnp.geomspace(1e-3, 10.0, 128)
    P_sub = theory.linear_matter_power(cosmo, k_sub * cosmo.h, jnp.array([0.0]), matter_type="cb")[0] * (cosmo.h**3)
    res = comp.compute(k_sub, P_sub)
    assert set(res.keys()) == {"P_1loop", "Ps", "Pd1d2", "Pd2d2", "Pd1s2", "Pd2s2", "Ps2s2", "sig3nl", "sig4"}
    assert res["Pd1d2"].shape == (128,)
    assert np.all(np.isfinite(np.asarray(res["Pd1d2"])))


def test_linear_bias_limit_matches_theory_shell_cls():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    windows = _gaussian_windows([0.30, 0.45, 0.60], sigma_z=0.05)
    lmax = 120
    b1 = jnp.array([1.3, 1.5, 1.8])

    cl_ref = np.asarray(
        theory.shell_cls(cosmo, windows, lmax, bias=b1, matter_type="cb", method="hybrid", ell_limber=60, n_k=1024)
    )
    params = eft.EftBiasParams(b1=b1, b2=0.0, bs2=0.0, b3nl=0.0, bk2=0.0, P_shot=0.0, coevolution=False)
    cl_eft = np.asarray(
        eft.shell_cls_eft(cosmo, windows, lmax, params, matter_type="cb", method="hybrid", ell_limber=60, n_k=1024)
    )

    np.testing.assert_allclose(cl_eft, cl_ref, rtol=1e-11, atol=1e-18)


def test_eft_symmetry_shot_noise_and_cross_gm_consistency():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    windows = _gaussian_windows([0.35, 0.45, 0.55], sigma_z=0.05)
    lmax = 160
    params = eft.EftBiasParams(
        b1=jnp.array([1.3, 1.5, 1.7]),
        b2=jnp.array([-0.2, 0.1, 0.4]),
        bs2=jnp.array([-0.17, -0.29, -0.40]),
        b3nl=jnp.array([0.03, 0.05, 0.07]),
        bk2=jnp.array([-0.5, -0.8, -1.0]),
        P_shot=jnp.array([100.0, 200.0, 300.0]),
    )

    basis = eft.shell_cls_eft_basis(cosmo, windows, lmax, matter_type="cb", method="limber")
    cl_gg, cl_gm = eft.combine_eft_basis(basis, params, return_gm=True)
    cl_gg_np = np.asarray(cl_gg)
    assert cl_gg_np.shape == (3, 3, lmax + 1)
    np.testing.assert_array_equal(cl_gg_np[:, :, 0], 0.0)
    np.testing.assert_allclose(cl_gg_np, np.swapaxes(cl_gg_np, 0, 1), rtol=1e-14, atol=1e-20)

    # Shot noise affects only the diagonal and is ell-independent for ell >= 1
    params_noshot = eft.EftBiasParams(
        b1=params.b1, b2=params.b2, bs2=params.bs2, b3nl=params.b3nl, bk2=params.bk2, P_shot=0.0
    )
    cl_noshot = np.asarray(eft.combine_eft_basis(basis, params_noshot))
    diff = cl_gg_np - cl_noshot
    for i in range(3):
        for j in range(3):
            if i == j:
                expected = float(params.P_shot[i]) * float(basis["shot_geom"][i])
                np.testing.assert_allclose(diff[i, i, 1:], expected, rtol=1e-13)
            else:
                np.testing.assert_allclose(diff[i, j, :], 0.0, atol=1e-20)

    # cross_cls_eft_gm with identical matter_windows matches combine_eft_basis(..., return_gm=True)
    cl_gm_cross = np.asarray(
        eft.cross_cls_eft_gm(cosmo, windows, windows, lmax, params, normalize_matter=True, matter_type="cb")
    )
    np.testing.assert_allclose(cl_gm_cross, np.asarray(cl_gm), rtol=1e-13, atol=1e-20)


def test_autodiff_cosmo_bias_coevolution_and_nz_shift():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    windows = _gaussian_windows([0.35, 0.50], sigma_z=0.05)
    lmax = 100
    ell_slice = slice(20, 101)

    def loss(om, s8, h, b1_0, b2_0, bk2_0, pshot_0, dz_0):
        c = theory.Cosmology(omega_m=om, sigma_8=s8, h=h, A_s=None)
        w0 = theory.RadialWindow(za=windows[0].za + dz_0, wa=windows[0].wa, zeff=windows[0].zeff + dz_0)
        ws = [w0, windows[1]]
        p = eft.EftBiasParams(
            b1=jnp.array([b1_0, 1.6]),
            b2=jnp.array([b2_0, 0.2]),
            bk2=jnp.array([bk2_0, -0.5]),
            P_shot=jnp.array([pshot_0, 150.0]),
            coevolution=True,
        )
        cl_gg, cl_gm = eft.shell_cls_eft(
            c, ws, lmax, p, return_gm=True, matter_type="cb", method="limber"
        )
        return jnp.sum(cl_gg[:, :, ell_slice] ** 2) + 0.5 * jnp.sum(cl_gm[:, :, ell_slice] ** 2)

    x0 = (0.3153, 0.811, 0.6736, 1.4, 0.25, -0.8, 120.0, 0.0)
    grads = jax.grad(loss, argnums=tuple(range(len(x0))))(*x0)

    eps_list = [1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-4, 1e-2, 1e-5]
    for idx, (g_ad, eps) in enumerate(zip(grads, eps_list, strict=True)):
        xp = list(x0)
        xm = list(x0)
        xp[idx] += eps
        xm[idx] -= eps
        g_fd = (float(loss(*xp)) - float(loss(*xm))) / (2.0 * eps)
        np.testing.assert_allclose(float(g_ad), g_fd, rtol=1e-4, atol=1e-18)


def test_theory_as_data_zero_chi2_and_nonlinear_signal():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    windows = _gaussian_windows([0.35, 0.50], sigma_z=0.04)
    lmax = 300
    params_true = eft.EftBiasParams(
        b1=jnp.array([1.4, 1.6]),
        b2=jnp.array([0.3, 0.5]),
        bk2=jnp.array([-1.0, -1.2]),
        coevolution=True,
    )
    cl_data = np.asarray(
        eft.shell_cls_eft(cosmo, windows, lmax, params_true, matter_type="cb", method="limber")
    )
    cl_model = np.asarray(
        eft.shell_cls_eft(cosmo, windows, lmax, params_true, matter_type="cb", method="limber")
    )
    # Theory-as-data exact chi^2 == 0
    np.testing.assert_allclose(cl_data, cl_model, rtol=0.0, atol=1e-20)

    # Nonlinear terms produce a significant (>1%) shift at ell = 200-300 (k ~ 0.15-0.25 h/Mpc)
    cl_lin = np.asarray(
        theory.shell_cls(cosmo, windows, lmax, bias=params_true.b1, matter_type="cb", method="limber")
    )
    rel_diff = np.abs(cl_data[0, 0, 200:] - cl_lin[0, 0, 200:]) / cl_lin[0, 0, 200:]
    assert float(np.max(rel_diff)) > 0.01


def test_lensing_kappa_window_differentiable_omega_m():
    z_grid = jnp.linspace(0.01, 2.0, 120)
    nz = jnp.exp(-0.5 * ((z_grid - 0.85) / 0.18) ** 2)
    lens_w = _gaussian_windows([0.35], sigma_z=0.05)
    params = eft.EftBiasParams(b1=jnp.array([1.4]), b2=jnp.array([0.2]), bk2=jnp.array([-0.8]), coevolution=True)

    def gk_sum(om):
        c = theory.Cosmology(omega_m=om, sigma_8=0.811, A_s=None)
        kw = eft.lensing_kappa_window(c, z_grid, nz, zeff=0.85)
        cl_gk = eft.cross_cls_eft_gm(c, lens_w, [kw], lmax=80, params=params, normalize_matter=False, matter_type="total")
        return jnp.sum(cl_gk[0, 0, 20:81])

    g_ad = float(jax.grad(gk_sum)(0.3153))
    eps = 1e-5
    g_fd = (float(gk_sum(0.3153 + eps)) - float(gk_sum(0.3153 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4)
    assert abs(g_ad) > 0.0

