"""Tests for Hoffman-Ribak and gradient-based constrained realizations."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus import condition, lognormal, sht

jax.config.update("jax_enable_x64", True)


def _toy_shell_cls(n_shells: int, lmax: int, ncorr: int | None = None) -> np.ndarray:
    """Smooth positive-definite shell C_ell matrix with zero monopole and dipole."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[2:] = 3e-4 / (ell[2:] + 12.0) ** 1.3
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        amp_i = 1.0 + 0.2 * i
        for j in range(n_shells):
            lag = abs(i - j)
            if ncorr is not None and lag > ncorr:
                continue
            amp_j = 1.0 + 0.2 * j
            corr = np.exp(-0.55 * lag) * np.exp(-lag * ell / (4.0 * max(lmax, 1)))
            cls[i, j] = np.sqrt(amp_i * amp_j) * corr * base
    return cls


def _load_dcsbi_draw_fn():
    """Load `_draw_multivariate_alms` from dcsbi/glass_sim.py for value-for-value verification."""
    path = Path("/project/def-waerbeke/cdaley/data-conditioned-sbi/src/dcsbi/glass_sim.py")
    if not path.exists():
        pytest.skip(f"Reference implementation not found at {path}")
    src_root = str(path.parent.parent)
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    spec = importlib.util.spec_from_file_location("dcsbi.glass_sim", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dcsbi.glass_sim"] = mod
    # Stub lightweight dcsbi.cosmology if heavy dependencies aren't needed by _draw_multivariate_alms
    try:
        spec.loader.exec_module(mod)
    except Exception:
        import types

        pkg = types.ModuleType("dcsbi")
        pkg.__path__ = [str(path.parent)]
        cosmo_stub = types.ModuleType("dcsbi.cosmology")
        cosmo_stub.CosmologyEmulator = object
        cosmo_stub.s8_to_sigma8 = lambda om, s8: s8
        sys.modules.setdefault("dcsbi", pkg)
        sys.modules["dcsbi.cosmology"] = cosmo_stub
        spec.loader.exec_module(mod)
    return mod._draw_multivariate_alms


def test_iternorm_covariance_matches_band_truncated_gls():
    """Verify `lognormal._iternorm_weights` realizes exact band-truncated covariance `L L^T`."""
    n_shells, lmax, ncorr = 6, 20, 2
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax, ncorr=ncorr))
    weights = lognormal._iternorm_weights(gls, ncorr)
    # Build dense L per ell
    l_mat = np.zeros((lmax + 1, n_shells, n_shells), dtype=np.float64)
    for i, w_i in enumerate(weights):
        w_np = np.asarray(w_i)
        n_used = w_np.shape[-1]
        l_mat[:, i, i - n_used + 1 : i + 1] = w_np
    cov_realized = np.einsum("lik,ljk->ijl", l_mat, l_mat)
    np.testing.assert_allclose(cov_realized, np.asarray(gls), rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize("ncorr", [None, 2])
def test_noiseless_exact_constraint_and_unconditioned_bit_identity(ncorr: int | None):
    """Noiseless linear conditioning hits `W a_cond == d_obs` and leaves unconditioned modes bit-identical."""
    n_shells, n_obs, lmax, lmax_cond = 5, 2, 24, 14
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax, ncorr=ncorr))
    rng = np.random.default_rng(11 + (0 if ncorr is None else ncorr))
    w = jnp.asarray(
        [
            [0.4, 0.3, 0.2, 0.1, 0.0],
            [0.0, 0.15, 0.25, 0.35, 0.25],
        ],
        dtype=jnp.float64,
    )
    n_real = (lmax + 1) ** 2
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    a_true = lognormal.correlate_latents(gls, z_true, lmax=lmax, ncorr=ncorr)
    # Truncate observed alms to lmax_cond packing to test cross-lmax embedding
    obs_full = jnp.einsum("ms,sp->mp", w, a_true)
    src_idx, dst_idx = condition._alm_transfer_indices(lmax, lmax_cond, 0, lmax_cond)
    d_obs = jnp.zeros((n_obs, sht.nalm(lmax_cond)), dtype=obs_full.dtype).at[:, dst_idx].set(
        obs_full[:, src_idx]
    )

    z_draw = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    a_uncond = lognormal.correlate_latents(gls, z_draw, lmax=lmax, ncorr=ncorr)
    a_cond_eager = condition.condition_hr(
        gls, d_obs, z_draw, obs_weights=w, noise_cov=None, lmin=2, lmax_cond=lmax_cond, ncorr=ncorr
    )
    a_cond = jax.jit(
        lambda z: condition.condition_hr(
            gls, d_obs, z, obs_weights=w, noise_cov=None, lmin=2, lmax_cond=lmax_cond, ncorr=ncorr
        )
    )(z_draw)

    ell, _ = sht.alm_ell_m(lmax)
    proj = np.asarray(jnp.einsum("ms,sp->mp", w, a_cond))
    obs_full_np = np.asarray(obs_full)
    m_in = (ell >= 2) & (ell <= lmax_cond)
    m_out = ~m_in
    np.testing.assert_allclose(proj[:, m_in], obs_full_np[:, m_in], rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(a_cond_eager)[:, m_out], np.asarray(a_uncond)[:, m_out])
    np.testing.assert_allclose(
        np.asarray(a_cond)[:, m_out], np.asarray(a_uncond)[:, m_out], rtol=1e-14, atol=1e-16
    )


def test_analytic_conditional_mean_and_covariance_ensemble():
    """Verify ensemble conditional mean and covariance per ell against exact analytic formulas."""
    n_shells, n_obs, lmax, lmax_cond = 4, 2, 20, 12
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    w = jnp.asarray(
        [
            [0.5, 0.3, 0.15, 0.05],
            [0.05, 0.25, 0.4, 0.3],
        ],
        dtype=jnp.float64,
    )
    ell_arr = np.arange(lmax + 1, dtype=np.float64)
    noise = jnp.asarray(
        np.stack(
            [
                3e-6 * (1.0 + 0.05 * ell_arr),
                2e-6 * (1.0 + 0.03 * ell_arr),
            ],
            axis=0,
        )
    )
    noise = noise.at[:, :2].set(0.0)

    rng = np.random.default_rng(42)
    n_real = (lmax + 1) ** 2
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    n_true = jnp.asarray(rng.standard_normal((n_obs, n_real)))
    a_true = lognormal.correlate_latents(gls, z_true, lmax=lmax)
    u_n = sht.real_to_complex_alm(n_true, lmax)
    ell_alm, m_alm = sht.alm_ell_m(lmax)
    d_obs = jnp.einsum("ms,sp->mp", w, a_true) + u_n * jnp.sqrt(noise)[:, ell_alm]

    ops = condition.condition_hr_operators(
        gls, obs_weights=w, noise_cov=noise, lmin=2, lmax_cond=lmax_cond
    )
    # Analytic conditional mean
    gain_l = jnp.moveaxis(ops.gain, -1, 0)
    mu_analytic = np.asarray(jnp.einsum("psm,mp->sp", gain_l[ell_alm], d_obs))
    cov_analytic = np.asarray(ops.cond_cov)  # (S, S, lmax+1)

    # Zero-latent call gives exact conditional mean
    mu_zero = np.asarray(
        condition.condition_hr(
            gls,
            d_obs,
            jnp.zeros((n_shells, n_real)),
            obs_weights=w,
            noise_cov=noise,
            noise_latents=jnp.zeros((n_obs, n_real)),
            lmin=2,
            lmax_cond=lmax_cond,
        )
    )
    np.testing.assert_allclose(mu_zero, mu_analytic, rtol=1e-14, atol=1e-16)

    # Ensemble of 2000 draws conditioned on the SAME fixed d_obs
    n_ens = 2000
    draw_fn = jax.jit(
        jax.vmap(
            lambda z, nz: condition.condition_hr(
                gls,
                d_obs,
                z,
                obs_weights=w,
                noise_cov=noise,
                noise_latents=nz,
                lmin=2,
                lmax_cond=lmax_cond,
            )
        )
    )
    z_ens = jnp.asarray(rng.standard_normal((n_ens, n_shells, n_real)))
    nz_ens = jnp.asarray(rng.standard_normal((n_ens, n_obs, n_real)))
    samples = np.asarray(draw_fn(z_ens, nz_ens))  # (N, S, nalm)

    mean_emp = samples.mean(axis=0)
    resid = samples - mean_emp[None, :, :]

    # Check mean and covariance per ell using real isometric weighting (m=0 weight 1, m>0 weight 2)
    mode_w = np.where(m_alm == 0, 1.0, 2.0)
    mean_z_scores = []
    cov_z_scores = []
    for l in range(2, lmax + 1):
        idx = np.where(ell_alm == l)[0]
        dof_l = 2 * l + 1
        c_ana = cov_analytic[:, :, l]

        # Check sample mean error normalized by expected MC variance C_cond / n_ens
        dm = mean_emp[:, idx] - mu_analytic[:, idx]
        # Quadratic form summed over m (2l+1 real degrees of freedom per shell)
        inv_c = np.linalg.inv(c_ana)
        q = np.sum(mode_w[idx] * np.real(np.einsum("sp,sr,rp->p", np.conj(dm), inv_c, dm)))
        # Expected q ~ chi2(n_shells * dof_l) / n_ens
        chi2_red = (n_ens * q) / (n_shells * dof_l)
        mean_z_scores.append((chi2_red - 1.0) / np.sqrt(2.0 / (n_shells * dof_l)))

        # Empirical per-ell covariance matrix averaged over both N and (2l+1) m-modes
        cov_emp = np.einsum(
            "p,nsp,ntp->st", mode_w[idx], np.conj(resid[:, :, idx]), resid[:, :, idx]
        ).real / ((n_ens - 1) * dof_l)
        # Standard error of Wishart covariance entry (i,j) with M = (n_ens-1)*dof_l real dof
        n_eff = (n_ens - 1) * dof_l
        se = np.sqrt((c_ana * c_ana + np.outer(np.diag(c_ana), np.diag(c_ana))) / n_eff)
        z_mat = (cov_emp - c_ana) / se
        cov_z_scores.append(z_mat[np.triu_indices(n_shells)])

    mean_z = np.array(mean_z_scores)
    cov_z = np.concatenate(cov_z_scores)
    assert np.max(np.abs(mean_z)) < 4.0, f"Conditional mean z-score outlier: max={np.max(np.abs(mean_z))}"
    assert np.max(np.abs(cov_z)) < 4.5, f"Conditional cov z-score outlier: max={np.max(np.abs(cov_z))}"
    assert 0.7 < np.std(cov_z) < 1.3, f"Expected unit-RMS cov z-scores, got std={np.std(cov_z)}"


def test_value_for_value_against_dcsbi_and_dr1_cmbx():
    """Compare value-for-value against dcsbi._draw_multivariate_alms and dr1_cmbx two-pass HR."""
    dcsbi_draw = _load_dcsbi_draw_fn()

    n_shells, n_obs, lmax, l_split = 4, 2, 24, 14
    gls_np = _toy_shell_cls(n_shells, lmax)
    cov_ell = np.moveaxis(gls_np, -1, 0)  # (lmax+1, S, S)
    w_np = np.array(
        [
            [0.5, 0.3, 0.15, 0.05],
            [0.05, 0.2, 0.45, 0.3],
        ],
        dtype=np.float64,
    )
    ell_arr = np.arange(lmax + 1, dtype=np.float64)
    n_ell_dcsbi = np.stack([2e-6 * (1.0 + 0.02 * ell_arr), 4e-6 * (1.0 + 0.04 * ell_arr)], axis=-1)  # (nl, M)

    rng = np.random.default_rng(77)
    n_real = (lmax + 1) ** 2
    z_obs = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    a_obs_true = lognormal.correlate_latents(jnp.asarray(gls_np), z_obs, lmax=lmax)
    d_obs_np = np.asarray(jnp.einsum("ms,sp->mp", jnp.asarray(w_np), a_obs_true))

    # (1) Zero-fluctuation RNG in dcsbi extracts its exact conditional mean mu = K @ d_obs
    class _ZeroRng:
        def standard_normal(self, shape):
            return np.zeros(shape, dtype=np.float64)

    mu_dcsbi = dcsbi_draw(
        cov_ell,
        lmax,
        _ZeroRng(),
        constrained_lmax=l_split,
        d_lm_obs=d_obs_np,
        w_partner=w_np,
        n_ell_partner=n_ell_dcsbi,
    )
    mu_fwd = np.asarray(
        condition.condition_hr(
            jnp.asarray(gls_np),
            jnp.asarray(d_obs_np),
            jnp.zeros((n_shells, n_real)),
            obs_weights=jnp.asarray(w_np),
            noise_cov=jnp.asarray(n_ell_dcsbi.T),
            noise_latents=jnp.zeros((n_obs, n_real)),
            lmin=2,
            lmax_cond=l_split,
        )
    )
    np.testing.assert_allclose(mu_fwd, mu_dcsbi, rtol=1e-13, atol=1e-16)

    # (2) Exact match of conditional covariance C_cond against dcsbi's formula
    ops = condition.condition_hr_operators(
        jnp.asarray(gls_np),
        obs_weights=jnp.asarray(w_np),
        noise_cov=jnp.asarray(n_ell_dcsbi.T),
        lmin=2,
        lmax_cond=l_split,
    )
    for l in range(2, l_split + 1):
        C = cov_ell[l]
        S = w_np @ C @ w_np.T + np.diag(n_ell_dcsbi[l])
        K = C @ w_np.T @ np.linalg.solve(S, np.eye(n_obs))
        c_cond_dcsbi = 0.5 * ((C - K @ w_np @ C) + (C - K @ w_np @ C).T)
        np.testing.assert_allclose(np.asarray(ops.gain[:, :, l]), K, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(np.asarray(ops.cond_cov[:, :, l]), c_cond_dcsbi, rtol=1e-13, atol=1e-15)

    # (3) Value-for-value match against dr1_cmbx two-pass external-field HR formula
    # External scalar kappa_in with minimum-norm target cross and f_cond_cap=0.98
    c_in = np.einsum("s,t,stl->l", w_np[0], w_np[0], gls_np) * 1.4
    # Target crosses for 2 observables (intentionally inflate ell=2,3 so f_cond_cap triggers)
    t_cross = np.einsum("ms,t,stl->ml", w_np, w_np[0], gls_np)
    t_cross[:, 2:4] *= 1.5
    c_ad = np.asarray(condition.min_norm_cross_cov(jnp.asarray(gls_np), jnp.asarray(w_np), jnp.asarray(t_cross)))
    z_lat = rng.standard_normal((n_shells, n_real))
    n_lat = rng.standard_normal((n_real,))
    kappa_in = d_obs_np[0]

    # Reference dr1_cmbx formula directly
    a_sim_ref = np.asarray(lognormal.correlate_latents(jnp.asarray(gls_np), jnp.asarray(z_lat), lmax=lmax))
    u_r_ref = np.asarray(sht.real_to_complex_alm(jnp.asarray(n_lat), lmax))
    ell_alm, _ = sht.alm_ell_m(lmax)
    c_ref = c_ad.copy()
    h_ref = np.zeros_like(c_ref)
    r_spec = np.zeros(lmax + 1)
    for l in range(2, lmax + 1):
        h_l = np.linalg.solve(cov_ell[l], c_ref[:, l])
        f_pre = float(h_l @ c_ref[:, l]) / c_in[l]
        if f_pre > 0.98:
            s_l = np.sqrt(0.98 / f_pre)
            c_ref[:, l] *= s_l
            h_l *= s_l
        h_ref[:, l] = h_l
        r_spec[l] = c_in[l] - float(h_l @ c_ref[:, l])
    kappa_sim = np.einsum("sp,sp->p", h_ref[:, ell_alm], a_sim_ref) + u_r_ref * np.sqrt(r_spec)[ell_alm]
    inv_cin = np.where(c_in > 0, 1.0 / np.where(c_in > 0, c_in, 1.0), 0.0)
    delta_k = (kappa_in - kappa_sim) * inv_cin[ell_alm]
    a_cond_dr1 = a_sim_ref + c_ref[:, ell_alm] * delta_k[None, :]

    a_cond_ours = np.asarray(
        condition.condition_hr(
            jnp.asarray(gls_np),
            jnp.asarray(kappa_in),
            jnp.asarray(z_lat),
            cross_cov=jnp.asarray(c_ad),
            obs_cov=jnp.asarray(c_in),
            noise_latents=jnp.asarray(n_lat),
            f_cond_cap=0.98,
            lmin=2,
        )
    )
    np.testing.assert_allclose(a_cond_ours, a_cond_dr1, rtol=1e-13, atol=1e-16)

    # Confirm f_cond_cap triggered on ell=2,3 and stayed untouched elsewhere
    ops_ext = condition.condition_hr_operators(
        jnp.asarray(gls_np),
        cross_cov=jnp.asarray(c_ad),
        obs_cov=jnp.asarray(c_in),
        f_cond_cap=0.98,
        lmin=2,
    )
    assert float(ops_ext.f_pre[2]) > 0.98 and np.isclose(float(ops_ext.f_cond[2]), 0.98, rtol=1e-12)
    assert float(ops_ext.scale[2]) < 1.0
    np.testing.assert_allclose(np.asarray(ops_ext.scale[4:]), 1.0, rtol=1e-14)


def test_condition_hr_gradients_vs_fd():
    """Verify jax.grad of condition_hr w.r.t. gls, obs_alm, obs_weights, noise_cov, and latents."""
    n_shells, n_obs, lmax, lmax_cond = 3, 2, 10, 8
    gls0 = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    w0 = jnp.asarray([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]], dtype=jnp.float64)
    ell = np.arange(lmax + 1, dtype=np.float64)
    n0 = jnp.asarray(np.stack([2e-6 * (1.0 + 0.1 * ell), 3e-6 * (1.0 + 0.05 * ell)]))
    n0 = n0.at[:, :2].set(0.0)

    rng = np.random.default_rng(101)
    n_real = (lmax + 1) ** 2
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    nz0 = jnp.asarray(rng.standard_normal((n_obs, n_real)))
    obs_r0 = jnp.asarray(1e-3 * rng.standard_normal((n_obs, n_real)))
    target_w = jnp.asarray(rng.standard_normal((n_shells, lmax + 1)))

    def loss(amp_g, w, n_scale, obs_r, z, nz):
        obs_alm = sht.real_to_complex_alm(obs_r, lmax)
        a_c = condition.condition_hr(
            amp_g * gls0,
            obs_alm,
            z,
            obs_weights=w,
            noise_cov=n_scale * n0,
            noise_latents=nz,
            lmin=2,
            lmax_cond=lmax_cond,
        )
        cls = jnp.stack([sht.alm2cl(a_c[i], lmax=lmax) for i in range(n_shells)])
        return jnp.sum(target_w * cls)

    f_jit = jax.jit(loss)
    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5)))(
        jnp.asarray(1.0), w0, jnp.asarray(1.0), obs_r0, z0, nz0
    )
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g))), "Found non-finite gradient in condition_hr"

    args = [jnp.asarray(1.0), w0, jnp.asarray(1.0), obs_r0, z0, nz0]
    eps = 1e-6
    for idx, (arg, g) in enumerate(zip(args, grads)):
        if arg.ndim == 0:
            v = jnp.asarray(1.0)
        else:
            v_np = rng.standard_normal(arg.shape)
            v = jnp.asarray(v_np / np.linalg.norm(v_np))
        args_p = list(args)
        args_m = list(args)
        args_p[idx] = arg + eps * v
        args_m[idx] = arg - eps * v
        fd = float((f_jit(*args_p) - f_jit(*args_m)) / (2.0 * eps))
        ad = float(jnp.sum(g * v))
        np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-11)


def test_masked_rto_exact_gaussian_posterior_and_lognormal_map_grad():
    """Verify exact Gaussian RTO matches closed-form masked posterior mean & cov, and lognormal MAP converges."""
    # Part 1: Exact matrix-inversion posterior check at nside=8, lmax=10, S=2
    nside, lmax, n_shells = 8, 10, 2
    npix = sht.nside2npix(nside)
    n_real = (lmax + 1) ** 2
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    born_w = jnp.asarray([0.4, 0.6], dtype=jnp.float64)

    # Half-sky mask (northern hemisphere)
    mask = np.zeros(npix, dtype=np.float64)
    mask[: npix // 2] = 1.0
    sigma_pix = 0.015
    inv_var = jnp.asarray(mask / (sigma_pix**2))

    rng = np.random.default_rng(314)
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    kappa_true = condition.forward_convergence_map(
        z_true, gls, variances, born_w, nside, lmax=lmax, model="gaussian"
    )
    data = kappa_true + jnp.asarray(sigma_pix * rng.standard_normal(npix)) * jnp.asarray(mask)

    # Build exact linear operator A: R^{S*n_real} -> R^{npix} via jacfwd
    def lin_fwd(z_flat):
        return condition.forward_convergence_map(
            z_flat.reshape((n_shells, n_real)), gls, variances, born_w, nside, lmax=lmax, model="gaussian"
        )

    a_mat = np.asarray(jax.jacfwd(lin_fwd)(jnp.zeros(n_shells * n_real)))  # (npix, D)
    w_vec = np.asarray(inv_var)
    prec = np.eye(n_shells * n_real) + a_mat.T @ (w_vec[:, None] * a_mat)
    cov_post_z = np.linalg.inv(prec)
    mu_post_z = cov_post_z @ (a_mat.T @ (w_vec * np.asarray(data)))
    mu_post_pix = a_mat @ mu_post_z
    var_post_pix = np.einsum("pi,ij,pj->p", a_mat, cov_post_z, a_mat)

    # Check MAP reproduces exact closed-form Gaussian posterior mean
    vg_g = condition.make_map_value_and_grad(gls, variances, born_w, nside, lmax=lmax, model="gaussian")
    z_map, info_map = condition.solve_map_latents(
        data, inv_var, gls, variances, born_w, nside, lmax=lmax, model="gaussian", gtol=1e-9, _vg_fn=vg_g
    )
    assert info_map["grad_norm_final"] < 1e-7
    np.testing.assert_allclose(np.asarray(z_map).ravel(), mu_post_z, rtol=1e-6, atol=1e-7)

    # Check ensemble of 120 RTO draws reproduces exact posterior mean & pixel variance inside and outside mask
    n_rto = 120
    kappas_rto = np.zeros((n_rto, npix))
    for i in range(n_rto):
        zp = jnp.asarray(rng.standard_normal((n_shells, n_real)))
        pn = jnp.asarray(rng.standard_normal(npix))
        z_opt, _ = condition.solve_map_latents(
            data,
            inv_var,
            gls,
            variances,
            born_w,
            nside,
            prior_mean=zp,
            pix_noise_std=pn,
            lmax=lmax,
            model="gaussian",
            gtol=1e-7,
            _vg_fn=vg_g,
        )
        kappas_rto[i] = np.asarray(
            condition.forward_convergence_map(z_opt, gls, variances, born_w, nside, lmax=lmax, model="gaussian")
        )

    emp_var_in = np.mean(np.var(kappas_rto[:, mask > 0], axis=0, ddof=1))
    ana_var_in = np.mean(var_post_pix[mask > 0])
    emp_var_out = np.mean(np.var(kappas_rto[:, mask == 0], axis=0, ddof=1))
    ana_var_out = np.mean(var_post_pix[mask == 0])
    # RTO mean matches exact MAP within ~3 sigma_MC, and variances inside & outside mask match within ~12%
    emp_mean = kappas_rto.mean(axis=0)
    z_mean_rms = np.sqrt(np.mean((emp_mean - mu_post_pix) ** 2 / (var_post_pix / n_rto)))
    assert z_mean_rms < 1.35, f"RTO mean z-score RMS too high: {z_mean_rms}"
    np.testing.assert_allclose(emp_var_in, ana_var_in, rtol=0.12)
    np.testing.assert_allclose(emp_var_out, ana_var_out, rtol=0.12)

    # Part 2: Lognormal MAP objective gradient vs FD and convergence
    kappa_ln = condition.forward_convergence_map(
        z_true, gls, variances, born_w, nside, lmax=lmax, model="lognormal"
    )
    data_ln = kappa_ln + jnp.asarray(sigma_pix * rng.standard_normal(npix)) * jnp.asarray(mask)
    vg_ln = condition.make_map_value_and_grad(gls, variances, born_w, nside, lmax=lmax, model="lognormal")
    z_test = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    v = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    v = v / jnp.linalg.norm(v)
    _, g_ln = vg_ln(z_test, data_ln, inv_var, jnp.zeros_like(z_test), jnp.zeros(npix))
    eps = 1e-6
    vp, _ = vg_ln(z_test + eps * v, data_ln, inv_var, jnp.zeros_like(z_test), jnp.zeros(npix))
    vm, _ = vg_ln(z_test - eps * v, data_ln, inv_var, jnp.zeros_like(z_test), jnp.zeros(npix))
    np.testing.assert_allclose(float(jnp.sum(g_ln * v)), float((vp - vm) / (2.0 * eps)), rtol=1e-6, atol=1e-10)

    z_ln_map, info_ln = condition.solve_map_latents(
        data_ln, inv_var, gls, variances, born_w, nside, lmax=lmax, model="lognormal", gtol=1e-7, _vg_fn=vg_ln
    )
    assert info_ln["loss_final"] < info_ln["loss_init"]
    assert info_ln["grad_norm_final"] < 1e-5


def test_min_norm_projection_avoids_c_inversion_and_handles_rank_deficiency():
    """Verify min_norm_cross_cov(return_projection=True, eigenvalue_rtol=...) + projection=..."""
    lmax = 16
    gls_np = _toy_shell_cls(4, lmax)
    # Make shell covariance singular by duplicating shell 0 into shell 3
    gls_sing = gls_np.copy()
    gls_sing[3, :] = gls_sing[0, :]
    gls_sing[:, 3] = gls_sing[:, 0]
    gls_sing[3, 3] = gls_sing[0, 0]

    # Rank-deficient observable matrix: obs 2 is exact linear combo of obs 0 and 1
    obs_w = np.array(
        [
            [0.6, 0.3, 0.1, 0.0],
            [0.1, 0.4, 0.5, 0.0],
            [0.7, 0.7, 0.6, 0.0],
        ],
        dtype=np.float64,
    )
    w_cmb = np.array([0.2, 0.3, 0.4, 0.1], dtype=np.float64)
    # Realizable target cross-spectrum t = A C w_cmb
    t_cross = np.einsum("ks,srl,r->kl", obs_w, gls_sing, w_cmb)
    c_in = np.einsum("s,srl,r->l", w_cmb, gls_sing, w_cmb) * 2.0

    c_ad, h_proj = condition.min_norm_cross_cov(
        jnp.asarray(gls_sing),
        jnp.asarray(obs_w),
        jnp.asarray(t_cross),
        eigenvalue_rtol=1e-12,
        return_projection=True,
    )
    assert np.all(np.isfinite(np.asarray(c_ad)))
    assert np.all(np.isfinite(np.asarray(h_proj)))
    # Check observable cross reconstruction A C_ad = t_cross
    reconstructed = np.einsum("ks,sl->kl", obs_w, np.asarray(c_ad))
    np.testing.assert_allclose(reconstructed[:, 2:], t_cross[:, 2:], rtol=1e-11, atol=1e-15)

    ops = condition.condition_hr_operators(
        jnp.asarray(gls_sing),
        cross_cov=c_ad,
        obs_cov=jnp.asarray(c_in),
        projection=h_proj,
        f_cond_cap=0.98,
        return_cond_cov=False,
    )
    assert ops.cond_cov is None
    assert np.all(np.isfinite(np.asarray(ops.gain)))
    assert np.all(np.asarray(ops.f_cond) <= 0.98 + 1e-12)

    # On full-rank gls, passing explicit projection matches C_l^{-1} path to machine precision
    t_full = np.einsum("ks,srl,r->kl", obs_w[:2], gls_np, w_cmb)
    c_ad_f, h_f = condition.min_norm_cross_cov(
        jnp.asarray(gls_np),
        jnp.asarray(obs_w[:2]),
        jnp.asarray(t_full),
        eigenvalue_rtol=1e-12,
        return_projection=True,
    )
    ops_with_h = condition.condition_hr_operators(
        jnp.asarray(gls_np), cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in), projection=h_f, f_cond_cap=0.98
    )
    ops_inv = condition.condition_hr_operators(
        jnp.asarray(gls_np), cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in), f_cond_cap=0.98
    )
    np.testing.assert_allclose(np.asarray(ops_with_h.gain), np.asarray(ops_inv.gain), rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ops_with_h.projection), np.asarray(ops_inv.projection), rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ops_with_h.f_cond), np.asarray(ops_inv.f_cond), rtol=1e-11, atol=1e-14)

    # Verify condition_hr works with explicit projection (and new scan path)
    rng = np.random.default_rng(123)
    n_real = (lmax + 1) ** 2
    z = jnp.asarray(rng.standard_normal((4, n_real)))
    zn = jnp.asarray(rng.standard_normal((1, n_real)))
    d_obs = sht.real_to_complex_alm(jnp.asarray(rng.standard_normal(n_real)), lmax) * jnp.sqrt(
        jnp.asarray(c_in)[sht.alm_ell_m(lmax)[0]]
    )
    a_with_h = condition.condition_hr(
        jnp.asarray(gls_np), d_obs, z, cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in), projection=h_f,
        noise_latents=zn, f_cond_cap=0.98,
    )
    a_inv = condition.condition_hr(
        jnp.asarray(gls_np), d_obs, z, cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in),
        noise_latents=zn, f_cond_cap=0.98,
    )
    np.testing.assert_allclose(np.asarray(a_with_h), np.asarray(a_inv), rtol=1e-11, atol=1e-14)
