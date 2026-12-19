"""Simulation-Based Inference (SBI) & SBC/TARP coverage verification for the UNIONS mirror.

Pure-JAX + Optax Neural Posterior Estimation (NPE) via an ensemble of conditional
full-covariance Mixture Density Networks (MDNs) with MOPED score compression,
paired with an exact matched gridded Gaussian-likelihood posterior and rigorous
Simulation-Based Calibration (SBC; Talts et al. 2018) and TARP (Lemos et al. 2023)
coverage diagnostics.

All inference utilities operate strictly on mock simulation suites.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy import stats


# ---------------------------------------------------------------------------
# 1. MOPED score compression & polynomial mean emulator
# ---------------------------------------------------------------------------


def moped_compression_matrix(
    jac: np.ndarray,
    prec: np.ndarray,
    *,
    cov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Gram-Schmidt orthonormalized MOPED compression matrix `B`.

    Parameters
    ----------
    jac : `(n_d, n_p)` Jacobian `d mu / d theta` at the fiducial point.
    prec : `(n_d, n_d)` inverse covariance matrix `C^{-1}`.
    cov : optional `(n_d, n_d)` covariance matrix `C` (used for orthonormalization;
        if None, uses `pinv(prec)`).

    Returns
    -------
    B : `(n_p, n_d)` compression matrix satisfying `B @ C @ B.T = I_{n_p}`
        and `(B @ J).T @ (B @ J) = J.T @ prec @ J` (100% Fisher preservation).
    fisher_preserved_frac : `(n_p,)` diagonal ratio `(B J)^T (B J) / (J^T P J)`.
    """
    j_mat = np.asarray(jac, dtype=np.float64)
    p_mat = 0.5 * (np.asarray(prec, dtype=np.float64) + np.asarray(prec, dtype=np.float64).T)
    c_mat = np.linalg.pinv(p_mat, rcond=1e-12) if cov is None else np.asarray(cov, dtype=np.float64)
    c_mat = 0.5 * (c_mat + c_mat.T)
    n_d, n_p = j_mat.shape

    b_rows: list[np.ndarray] = []
    for alpha in range(n_p):
        g = p_mat @ j_mat[:, alpha]
        # Orthogonalize against previous MOPED vectors under C inner product: b_k^T C g = 0
        for b_prev in b_rows:
            proj = float(b_prev @ (c_mat @ g))
            g = g - proj * b_prev
        norm_sq = float(g @ (c_mat @ g))
        if norm_sq <= 1e-24:
            b_rows.append(np.zeros(n_d, dtype=np.float64))
        else:
            b_rows.append(g / math.sqrt(norm_sq))

    b_mat = np.stack(b_rows, axis=0)  # (n_p, n_d)
    f_full = j_mat.T @ p_mat @ j_mat
    bj = b_mat @ j_mat
    f_comp = bj.T @ bj
    frac = np.diag(f_comp) / np.maximum(np.diag(f_full), 1e-30)
    return b_mat, frac


@dataclass(frozen=True)
class PolynomialMeanEmulator:
    """Regularized degree-2 polynomial mean emulator `mu(theta)` for matched Gaussian likelihood."""

    theta_mean: np.ndarray
    theta_std: np.ndarray
    weights: np.ndarray  # (n_basis, n_d)
    degree: int = 2

    @staticmethod
    def _design_matrix(z: np.ndarray, degree: int) -> np.ndarray:
        n, d = z.shape
        cols = [np.ones((n, 1), dtype=np.float64), z]
        if degree >= 2:
            quad = []
            for i in range(d):
                for j in range(i, d):
                    quad.append((z[:, i] * z[:, j])[:, None])
            cols.extend(quad)
        if degree >= 3:
            cub = []
            for i in range(d):
                for j in range(i, d):
                    for k in range(j, d):
                        cub.append((z[:, i] * z[:, j] * z[:, k])[:, None])
            cols.extend(cub)
        return np.concatenate(cols, axis=1)

    @classmethod
    def fit(
        cls,
        theta: np.ndarray,
        data: np.ndarray,
        *,
        degree: int = 2,
        ridge: float = 1e-4,
    ) -> PolynomialMeanEmulator:
        th = np.asarray(theta, dtype=np.float64)
        y = np.asarray(data, dtype=np.float64)
        mu = np.mean(th, axis=0)
        sd = np.maximum(np.std(th, axis=0), 1e-12)
        z = (th - mu[None, :]) / sd[None, :]
        phi = cls._design_matrix(z, degree)
        reg = ridge * np.eye(phi.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        w = np.linalg.solve(phi.T @ phi + reg, phi.T @ y)
        return cls(theta_mean=mu, theta_std=sd, weights=w, degree=int(degree))

    def predict(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        z = (th - self.theta_mean[None, :]) / self.theta_std[None, :]
        phi = self._design_matrix(z, self.degree)
        return phi @ self.weights


# ---------------------------------------------------------------------------
# 2. Matched Gridded Gaussian-Likelihood Posterior (exact 2D, zero MCMC error)
# ---------------------------------------------------------------------------


def gaussian_posterior_grid_2d(
    data_obs: np.ndarray,
    emulator: PolynomialMeanEmulator,
    prec: np.ndarray,
    prior_bounds: tuple[tuple[float, float], tuple[float, float]],
    *,
    n_grid: int = 120,
    n_samples: int = 2000,
    seed: int = 0,
) -> dict:
    """Evaluate exact 2D Gaussian-likelihood posterior on a dense grid over `prior_bounds`.

    Returns exact posterior mean, covariance, grid log-posterior, and `n_samples` i.i.d.
    jittered samples from the 2D posterior (zero MCMC autocorrelation).
    """
    (x0, x1), (y0, y1) = prior_bounds
    gx = np.linspace(x0, x1, int(n_grid))
    gy = np.linspace(y0, y1, int(n_grid))
    dx = gx[1] - gx[0]
    dy = gy[1] - gy[0]
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)  # (G^2, 2)

    mu_grid = emulator.predict(pts)  # (G^2, n_d)
    d_obs = np.asarray(data_obs, dtype=np.float64)
    p_mat = 0.5 * (np.asarray(prec, dtype=np.float64) + np.asarray(prec, dtype=np.float64).T)

    # Batch over observations if 2D, else single observation
    single = d_obs.ndim == 1
    if single:
        d_obs = d_obs[None, :]

    n_obs = d_obs.shape[0]
    rng = np.random.default_rng(int(seed))
    samples_all = np.zeros((n_obs, int(n_samples), 2), dtype=np.float64)
    means_all = np.zeros((n_obs, 2), dtype=np.float64)
    covs_all = np.zeros((n_obs, 2, 2), dtype=np.float64)
    logp_last = None

    # Precompute mu P mu^T for fast vectorized evaluation:
    # chi2(d, mu) = (d - mu) P (d - mu)^T = d P d - 2 d P mu^T + mu P mu^T
    p_mu = mu_grid @ p_mat  # (G^2, n_d)
    mu_p_mu = np.sum(p_mu * mu_grid, axis=1)  # (G^2,)

    for i in range(n_obs):
        di = d_obs[i]
        quad = mu_p_mu - 2.0 * (p_mu @ di) + float(di @ (p_mat @ di))
        logp = -0.5 * quad
        logp -= np.max(logp)
        w = np.exp(logp)
        w /= np.sum(w)
        logp_last = logp.reshape(int(n_grid), int(n_grid))

        mean_i = w @ pts
        diff = pts - mean_i[None, :]
        cov_i = (diff.T * w[None, :]) @ diff
        means_all[i] = mean_i
        covs_all[i] = cov_i

        idx = rng.choice(pts.shape[0], size=int(n_samples), replace=True, p=w)
        # Sub-cell uniform jitter keeps samples continuous within the prior box
        s = pts[idx].copy()
        s[:, 0] = np.clip(s[:, 0] + rng.uniform(-0.5 * dx, 0.5 * dx, size=int(n_samples)), x0, x1)
        s[:, 1] = np.clip(s[:, 1] + rng.uniform(-0.5 * dy, 0.5 * dy, size=int(n_samples)), y0, y1)
        samples_all[i] = s

    if single:
        return {
            "samples": samples_all[0],
            "mean": means_all[0],
            "cov": covs_all[0],
            "grid_x": gx,
            "grid_y": gy,
            "logp_grid": logp_last,
        }
    return {
        "samples": samples_all,
        "means": means_all,
        "covs": covs_all,
        "grid_x": gx,
        "grid_y": gy,
    }


# ---------------------------------------------------------------------------
# 2b. Smooth SPD Cosmology-Dependent Covariance Emulator & C(theta) Likelihood
# ---------------------------------------------------------------------------


def _sym_logm_spd(mat: np.ndarray, *, min_eig: float = 1e-8) -> np.ndarray:
    """Symmetric matrix logarithm for an SPD matrix via eigendecomposition."""
    m = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    w, v = np.linalg.eigh(m)
    w_clamped = np.maximum(w, float(min_eig))
    return (v * np.log(w_clamped)[None, :]) @ v.T


def _sym_expm(mat: np.ndarray) -> np.ndarray:
    """Symmetric matrix exponential via eigendecomposition (guaranteed strictly SPD)."""
    m = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    w, v = np.linalg.eigh(m)
    w_clip = np.clip(w, -40.0, 40.0)
    out = (v * np.exp(w_clip)[None, :]) @ v.T
    return 0.5 * (out + out.T)


@dataclass(frozen=True)
class CosmologyCovarianceEmulator:
    """Smooth, strictly SPD cosmology-dependent covariance emulator `C(theta)`.

    Factorizes each anchor covariance `C_k = diag(sigma_k) R_k diag(sigma_k)` and fits
    regularized degree-`degree` polynomials in standardized `theta` to:
      1. `log(sigma_k)` (elementwise log standard deviations), and
      2. `logm(R_k)` (Log-Euclidean matrix logarithm of the correlation matrix;
         Arsigny et al. 2006).

    Reconstructing `R(theta) = norm_corr(expm(L(theta)))` and
    `C(theta) = diag(exp(log_sigma(theta))) R(theta) diag(exp(log_sigma(theta)))`
    guarantees strict positive-definiteness everywhere in parameter space.
    """

    theta_mean: np.ndarray
    theta_std: np.ndarray
    w_log_std: np.ndarray  # (n_basis, n_d)
    w_logm_triu: np.ndarray  # (n_basis, n_triu)
    n_d: int
    degree: int = 2
    min_eig_floor: float = 1e-6

    @classmethod
    def fit(
        cls,
        theta_anchors: np.ndarray,
        cov_anchors: np.ndarray,
        *,
        degree: int = 2,
        ridge: float = 1e-4,
        min_eig_floor: float = 1e-6,
    ) -> CosmologyCovarianceEmulator:
        th = np.asarray(theta_anchors, dtype=np.float64)
        covs = np.asarray(cov_anchors, dtype=np.float64)
        if th.ndim != 2 or covs.ndim != 3 or covs.shape[0] != th.shape[0]:
            raise ValueError(f"Expected theta (K, P) and covs (K, D, D), got {th.shape} and {covs.shape}")
        n_k, n_d, _ = covs.shape

        mu = np.mean(th, axis=0)
        sd = np.maximum(np.std(th, axis=0), 1e-12)
        z = (th - mu[None, :]) / sd[None, :]
        phi = PolynomialMeanEmulator._design_matrix(z, int(degree))
        reg = float(ridge) * np.eye(phi.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        pinv_phi = np.linalg.solve(phi.T @ phi + reg, phi.T)  # (n_basis, K)

        triu_i, triu_j = np.triu_indices(n_d)
        log_stds = np.zeros((n_k, n_d), dtype=np.float64)
        logm_triu = np.zeros((n_k, triu_i.size), dtype=np.float64)

        for k in range(n_k):
            ck = 0.5 * (covs[k] + covs[k].T)
            std_k = np.sqrt(np.maximum(np.diag(ck), 1e-30))
            r_k = (ck / std_k[:, None]) / std_k[None, :]
            r_k = 0.5 * (r_k + r_k.T)
            np.fill_diagonal(r_k, 1.0)
            log_stds[k] = np.log(std_k)
            lk = _sym_logm_spd(r_k, min_eig=min_eig_floor)
            logm_triu[k] = lk[triu_i, triu_j]

        w_log_std = pinv_phi @ log_stds
        w_logm_triu = pinv_phi @ logm_triu
        return cls(
            theta_mean=mu,
            theta_std=sd,
            w_log_std=w_log_std,
            w_logm_triu=w_logm_triu,
            n_d=n_d,
            degree=int(degree),
            min_eig_floor=float(min_eig_floor),
        )

    def predict_cov(self, theta: np.ndarray) -> np.ndarray:
        """Predict strictly SPD covariance matrix `C(theta)` for `(P,)` or `(N, P)` input."""
        th_in = np.asarray(theta, dtype=np.float64)
        single = th_in.ndim == 1
        th = np.atleast_2d(th_in)
        z = (th - self.theta_mean[None, :]) / self.theta_std[None, :]
        phi = PolynomialMeanEmulator._design_matrix(z, self.degree)

        log_s = phi @ self.w_log_std  # (N, D)
        triu_vals = phi @ self.w_logm_triu  # (N, n_triu)
        triu_i, triu_j = np.triu_indices(self.n_d)

        n_pts = th.shape[0]
        covs = np.zeros((n_pts, self.n_d, self.n_d), dtype=np.float64)
        for i in range(n_pts):
            l_mat = np.zeros((self.n_d, self.n_d), dtype=np.float64)
            l_mat[triu_i, triu_j] = triu_vals[i]
            l_mat[triu_j, triu_i] = triu_vals[i]
            r_raw = _sym_expm(l_mat)
            d_inv = 1.0 / np.sqrt(np.maximum(np.diag(r_raw), 1e-30))
            r_corr = (r_raw * d_inv[:, None]) * d_inv[None, :]
            r_corr = 0.5 * (r_corr + r_corr.T)
            np.fill_diagonal(r_corr, 1.0)
            s_i = np.exp(np.clip(log_s[i], -35.0, 35.0))
            c_i = (r_corr * s_i[:, None]) * s_i[None, :]
            covs[i] = 0.5 * (c_i + c_i.T)
        return covs[0] if single else covs

    def anchor_fit_diagnostics(self, theta_anchors: np.ndarray, cov_anchors: np.ndarray) -> dict:
        """Return relative Frobenius error, log-det error, and conditioning across anchors."""
        pred = self.predict_cov(theta_anchors)
        rel_frob = []
        logdet_err = []
        min_eigs = []
        for k in range(theta_anchors.shape[0]):
            ck = 0.5 * (cov_anchors[k] + cov_anchors[k].T)
            pk = pred[k]
            rel_frob.append(float(np.linalg.norm(pk - ck, ord="fro") / max(np.linalg.norm(ck, ord="fro"), 1e-30)))
            _, ld_true = np.linalg.slogdet(ck)
            _, ld_pred = np.linalg.slogdet(pk)
            logdet_err.append(float(abs(ld_pred - ld_true)))
            std_p = np.sqrt(np.maximum(np.diag(pk), 1e-30))
            rp = (pk / std_p[:, None]) / std_p[None, :]
            min_eigs.append(float(np.min(np.linalg.eigvalsh(0.5 * (rp + rp.T)))))
        return {
            "median_rel_frobenius_err": float(np.median(rel_frob)),
            "max_rel_frobenius_err": float(np.max(rel_frob)),
            "median_abs_logdet_err": float(np.median(logdet_err)),
            "min_corr_eig_across_anchors": float(np.min(min_eigs)),
        }


def gaussian_posterior_grid_2d_cosmo_cov(
    data_obs: np.ndarray,
    mean_emulator: PolynomialMeanEmulator,
    cov_emulator: CosmologyCovarianceEmulator,
    prior_bounds: tuple[tuple[float, float], tuple[float, float]],
    *,
    n_grid: int = 80,
    n_samples: int = 2000,
    batch_grid: int = 128,
    include_logdet: bool = True,
    seed: int = 0,
) -> dict:
    """Evaluate exact 2D Gaussian-likelihood posterior with cosmology-dependent `C(theta)`.

    Computes `log p(theta | d) = -0.5 * [log|C(theta)| + (d - mu(theta))^T C(theta)^{-1} (d - mu(theta))]`
    on a dense `n_grid x n_grid` grid over `prior_bounds`, batched over grid points for low
    memory usage while evaluating all `data_obs` simultaneously.
    """
    (x0, x1), (y0, y1) = prior_bounds
    gx = np.linspace(x0, x1, int(n_grid))
    gy = np.linspace(y0, y1, int(n_grid))
    dx = gx[1] - gx[0]
    dy = gy[1] - gy[0]
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)  # (G^2, 2)
    n_pts = pts.shape[0]

    mu_grid = mean_emulator.predict(pts)  # (G^2, D)
    d_obs = np.asarray(data_obs, dtype=np.float64)
    single = d_obs.ndim == 1
    if single:
        d_obs = d_obs[None, :]
    n_obs = d_obs.shape[0]

    logp_mat = np.zeros((n_obs, n_pts), dtype=np.float64)
    min_eig_seen = float("inf")

    for start in range(0, n_pts, int(batch_grid)):
        end = min(start + int(batch_grid), n_pts)
        cov_b = cov_emulator.predict_cov(pts[start:end])  # (B, D, D)
        mu_b = mu_grid[start:end]  # (B, D)
        for loc_i in range(end - start):
            g_i = start + loc_i
            c_g = cov_b[loc_i]
            # Cholesky solve for exact logdet and quadratic form across all n_obs mocks
            try:
                chol = np.linalg.cholesky(c_g)
            except np.linalg.LinAlgError:
                w, v = np.linalg.eigh(0.5 * (c_g + c_g.T))
                w = np.maximum(w, 1e-12)
                c_g = (v * w[None, :]) @ v.T
                chol = np.linalg.cholesky(0.5 * (c_g + c_g.T))
            diag_c = np.diag(chol)
            min_eig_seen = min(min_eig_seen, float(np.min(diag_c) ** 2))
            logdet_g = 2.0 * float(np.sum(np.log(np.maximum(diag_c, 1e-30))))
            diff = d_obs - mu_b[loc_i][None, :]  # (N_obs, D)
            y = np.linalg.solve(chol, diff.T)  # (D, N_obs)
            quad = np.sum(y * y, axis=0)  # (N_obs,)
            logp_mat[:, g_i] = -0.5 * (quad + (logdet_g if include_logdet else 0.0))

    rng = np.random.default_rng(int(seed))
    samples_all = np.zeros((n_obs, int(n_samples), 2), dtype=np.float64)
    means_all = np.zeros((n_obs, 2), dtype=np.float64)
    covs_all = np.zeros((n_obs, 2, 2), dtype=np.float64)
    logp_last = None

    for i in range(n_obs):
        lp = logp_mat[i] - np.max(logp_mat[i])
        w = np.exp(lp)
        w /= np.sum(w)
        logp_last = lp.reshape(int(n_grid), int(n_grid))

        mean_i = w @ pts
        diff = pts - mean_i[None, :]
        cov_i = (diff.T * w[None, :]) @ diff
        means_all[i] = mean_i
        covs_all[i] = cov_i

        idx = rng.choice(n_pts, size=int(n_samples), replace=True, p=w)
        s = pts[idx].copy()
        s[:, 0] = np.clip(s[:, 0] + rng.uniform(-0.5 * dx, 0.5 * dx, size=int(n_samples)), x0, x1)
        s[:, 1] = np.clip(s[:, 1] + rng.uniform(-0.5 * dy, 0.5 * dy, size=int(n_samples)), y0, y1)
        samples_all[i] = s

    if single:
        return {
            "samples": samples_all[0],
            "mean": means_all[0],
            "cov": covs_all[0],
            "grid_x": gx,
            "grid_y": gy,
            "logp_grid": logp_last,
            "min_grid_eig": min_eig_seen,
        }
    return {
        "samples": samples_all,
        "means": means_all,
        "covs": covs_all,
        "grid_x": gx,
        "grid_y": gy,
        "min_grid_eig": min_eig_seen,
    }


# ---------------------------------------------------------------------------
# 3. Pure-JAX Conditional Mixture Density Network (MDN) NPE Ensemble
# ---------------------------------------------------------------------------


def _init_mlp(key: jax.Array, dims: Sequence[int]) -> list[tuple[jax.Array, jax.Array]]:
    params = []
    keys = jax.random.split(key, len(dims) - 1)
    for k, (d_in, d_out) in zip(keys, zip(dims[:-1], dims[1:])):
        scale = math.sqrt(2.0 / max(d_in, 1))
        w = jax.random.normal(k, (d_in, d_out), dtype=jnp.float32) * scale
        b = jnp.zeros((d_out,), dtype=jnp.float32)
        params.append((w, b))
    return params


def _mlp_forward(params: list[tuple[jax.Array, jax.Array]], x: jax.Array) -> jax.Array:
    h = x
    for w, b in params[:-1]:
        h = jax.nn.silu(h @ w + b)
    w_last, b_last = params[-1]
    return h @ w_last + b_last


def _unpack_mdn_outputs(
    raw: jax.Array, n_comp: int, d_theta: int, min_scale: float = 1e-2
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack raw MLP output into `(log_pi, means, chol_L)` for a full-covariance MDN."""
    batch = raw.shape[0]
    n_tril = d_theta * (d_theta + 1) // 2
    idx0 = n_comp
    idx1 = idx0 + n_comp * d_theta
    logits = raw[:, :idx0]
    log_pi = jax.nn.log_softmax(logits, axis=-1)  # (B, M)
    means = raw[:, idx0:idx1].reshape(batch, n_comp, d_theta)  # (B, M, D)
    tril_raw = raw[:, idx1 : idx1 + n_comp * n_tril].reshape(batch, n_comp, n_tril)

    # Assemble lower-triangular Cholesky matrix L with strictly positive diagonal
    tril_i, tril_j = np.tril_indices(d_theta)
    diag_mask = tril_i == tril_j
    l_mat = jnp.zeros((batch, n_comp, d_theta, d_theta), dtype=raw.dtype)
    vals = jnp.where(
        jnp.asarray(diag_mask)[None, None, :],
        jax.nn.softplus(tril_raw) + min_scale,
        tril_raw,
    )
    l_mat = l_mat.at[:, :, tril_i, tril_j].set(vals)
    return log_pi, means, l_mat


def _mdn_log_prob(
    params: list[tuple[jax.Array, jax.Array]],
    x: jax.Array,
    theta: jax.Array,
    n_comp: int,
    d_theta: int,
) -> jax.Array:
    """Compute exact log q(theta | x) for a batch of `(x, theta)` pairs."""
    raw = _mlp_forward(params, x)
    log_pi, means, l_mat = _unpack_mdn_outputs(raw, n_comp, d_theta)
    diff = theta[:, None, :] - means  # (B, M, D)
    # Solve L y = diff -> y = L^{-1} diff
    y = jax.scipy.linalg.solve_triangular(l_mat, diff[..., None], lower=True)[..., 0]
    quad = jnp.sum(y * y, axis=-1)  # (B, M)
    diag_l = jnp.diagonal(l_mat, axis1=-2, axis2=-1)  # (B, M, D)
    log_det = jnp.sum(jnp.log(jnp.maximum(diag_l, 1e-8)), axis=-1)  # (B, M)
    log_comp = -0.5 * (d_theta * math.log(2.0 * math.pi) + quad) - log_det
    return jax.scipy.special.logsumexp(log_pi + log_comp, axis=-1)


@dataclass
class ConditionalMDNEnsemble:
    """Ensemble of pure-JAX conditional full-covariance Mixture Density Networks for NPE."""

    members: list[list[tuple[np.ndarray, np.ndarray]]]
    x_mean: np.ndarray
    x_std: np.ndarray
    th_mean: np.ndarray
    th_std: np.ndarray
    n_comp: int
    d_theta: int
    prior_bounds: tuple[tuple[float, float], ...]
    val_losses: list[float]

    @classmethod
    def train(
        cls,
        x_train: np.ndarray,
        theta_train: np.ndarray,
        x_val: np.ndarray,
        theta_val: np.ndarray,
        prior_bounds: Sequence[tuple[float, float]],
        *,
        n_ensemble: int = 5,
        n_comp: int = 6,
        hidden_dims: Sequence[int] = (64, 64),
        n_epochs: int = 600,
        batch_size: int = 128,
        lr: float = 2e-3,
        weight_decay: float = 1e-3,
        patience: int = 60,
        seed: int = 42,
    ) -> ConditionalMDNEnsemble:
        """Train an ensemble of `n_ensemble` MDNs with AdamW + cosine decay + early stopping."""
        xt = np.asarray(x_train, dtype=np.float32)
        tt = np.asarray(theta_train, dtype=np.float32)
        xv = np.asarray(x_val, dtype=np.float32)
        tv = np.asarray(theta_val, dtype=np.float32)

        x_mean = np.mean(xt, axis=0)
        x_std = np.maximum(np.std(xt, axis=0), 1e-6)
        th_mean = np.mean(tt, axis=0)
        th_std = np.maximum(np.std(tt, axis=0), 1e-6)

        xt_s = jnp.asarray((xt - x_mean[None, :]) / x_std[None, :], dtype=jnp.float32)
        tt_s = jnp.asarray((tt - th_mean[None, :]) / th_std[None, :], dtype=jnp.float32)
        xv_s = jnp.asarray((xv - x_mean[None, :]) / x_std[None, :], dtype=jnp.float32)
        tv_s = jnp.asarray((tv - th_mean[None, :]) / th_std[None, :], dtype=jnp.float32)

        n_tr = xt.shape[0]
        d_x = xt.shape[1]
        d_th = tt.shape[1]
        n_tril = d_th * (d_th + 1) // 2
        d_out = int(n_comp) * (1 + d_th + n_tril)
        dims = [d_x, *[int(h) for h in hidden_dims], d_out]

        steps_per_epoch = max(n_tr // int(batch_size), 1)
        total_steps = int(n_epochs) * steps_per_epoch
        schedule = optax.cosine_decay_schedule(init_value=float(lr), decay_steps=max(total_steps, 1), alpha=0.05)
        optimizer = optax.chain(
            optax.clip_by_global_norm(5.0),
            optax.adamw(learning_rate=schedule, weight_decay=float(weight_decay)),
        )

        @jax.jit
        def _loss_fn(p, bx, bth):
            return -jnp.mean(_mdn_log_prob(p, bx, bth, int(n_comp), d_th))

        @jax.jit
        def _step(p, opt_state, bx, bth):
            loss, grads = jax.value_and_grad(_loss_fn)(p, bx, bth)
            updates, opt_state = optimizer.update(grads, opt_state, p)
            p = optax.apply_updates(p, updates)
            return p, opt_state, loss

        members: list[list[tuple[np.ndarray, np.ndarray]]] = []
        val_losses: list[float] = []
        rng_np = np.random.default_rng(int(seed))

        for m_idx in range(int(n_ensemble)):
            key = jax.random.key(int(seed) + 1000 * m_idx)
            p = _init_mlp(key, dims)
            opt_state = optimizer.init(p)
            best_val = float("inf")
            best_p = p
            no_imp = 0

            for _epoch in range(int(n_epochs)):
                perm = rng_np.permutation(n_tr)
                for start in range(0, n_tr, int(batch_size)):
                    idx = perm[start : start + int(batch_size)]
                    if idx.size < 8:
                        continue
                    p, opt_state, _ = _step(p, opt_state, xt_s[idx], tt_s[idx])

                vloss = float(_loss_fn(p, xv_s, tv_s))
                if vloss < best_val - 1e-5:
                    best_val = vloss
                    best_p = jax.tree_util.tree_map(lambda a: a.copy(), p)
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= int(patience):
                        break

            members.append([(np.asarray(w), np.asarray(b)) for w, b in best_p])
            val_losses.append(best_val)

        return cls(
            members=members,
            x_mean=x_mean.astype(np.float64),
            x_std=x_std.astype(np.float64),
            th_mean=th_mean.astype(np.float64),
            th_std=th_std.astype(np.float64),
            n_comp=int(n_comp),
            d_theta=d_th,
            prior_bounds=tuple((float(a), float(b)) for a, b in prior_bounds),
            val_losses=val_losses,
        )

    def sample(
        self,
        x_obs: np.ndarray,
        *,
        n_samples: int = 2000,
        seed: int = 0,
        enforce_prior: bool = True,
    ) -> np.ndarray:
        """Draw `n_samples` i.i.d. posterior samples per observation in `x_obs`.

        If `x_obs` has shape `(d_x,)`, returns `(n_samples, d_theta)`.
        If `x_obs` has shape `(N, d_x)`, returns `(N, n_samples, d_theta)`.
        """
        x_arr = np.asarray(x_obs, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            x_arr = x_arr[None, :]
        x_s = jnp.asarray((x_arr - self.x_mean[None, :]) / self.x_std[None, :], dtype=jnp.float32)

        n_obs = x_arr.shape[0]
        k_ens = len(self.members)
        rng = np.random.default_rng(int(seed))

        # Precompute MDN parameters for all ensemble members
        pis_all, means_all, ls_all = [], [], []
        for m in self.members:
            p_j = [(jnp.asarray(w), jnp.asarray(b)) for w, b in m]
            raw = _mlp_forward(p_j, x_s)
            log_pi, means, l_mat = _unpack_mdn_outputs(raw, self.n_comp, self.d_theta)
            pis_all.append(np.asarray(jnp.exp(log_pi), dtype=np.float64))
            means_all.append(np.asarray(means, dtype=np.float64))
            ls_all.append(np.asarray(l_mat, dtype=np.float64))

        out = np.zeros((n_obs, int(n_samples), self.d_theta), dtype=np.float64)
        lo = np.array([b[0] for b in self.prior_bounds], dtype=np.float64)
        hi = np.array([b[1] for b in self.prior_bounds], dtype=np.float64)

        for i in range(n_obs):
            collected = []
            needed = int(n_samples)
            attempts = 0
            while needed > 0 and attempts < 20:
                n_draw = max(int(needed * 1.4), needed + 64)
                mem_idx = rng.integers(0, k_ens, size=n_draw)
                draws = np.zeros((n_draw, self.d_theta), dtype=np.float64)
                for m_idx in range(k_ens):
                    sel = np.flatnonzero(mem_idx == m_idx)
                    if sel.size == 0:
                        continue
                    probs = pis_all[m_idx][i]
                    probs = probs / np.sum(probs)
                    comp_idx = rng.choice(self.n_comp, size=sel.size, p=probs)
                    eps = rng.normal(0.0, 1.0, size=(sel.size, self.d_theta))
                    mu_c = means_all[m_idx][i][comp_idx]
                    l_c = ls_all[m_idx][i][comp_idx]
                    z_draw = mu_c + np.einsum("nij,nj->ni", l_c, eps)
                    draws[sel] = z_draw * self.th_std[None, :] + self.th_mean[None, :]
                if enforce_prior:
                    in_box = np.all((draws >= lo[None, :]) & (draws <= hi[None, :]), axis=1)
                    draws = draws[in_box]
                if draws.shape[0] > 0:
                    take = min(draws.shape[0], needed)
                    collected.append(draws[:take])
                    needed -= take
                attempts += 1
            if needed > 0:
                # Fallback: clip actual draws to prior box with tiny jitter so extreme OOD
                # observations never collapse to zero variance (std = 0).
                if collected:
                    base = np.concatenate(collected, axis=0)
                    idx_f = rng.integers(0, base.shape[0], size=needed)
                    fallback = base[idx_f].copy()
                else:
                    # Redraw once without prior rejection and clip to prior box
                    m_pick = int(rng.integers(0, k_ens))
                    probs = pis_all[m_pick][i]
                    probs = probs / np.sum(probs)
                    c_idx = rng.choice(self.n_comp, size=needed, p=probs)
                    eps = rng.normal(0.0, 1.0, size=(needed, self.d_theta))
                    z_d = means_all[m_pick][i][c_idx] + np.einsum("nij,nj->ni", ls_all[m_pick][i][c_idx], eps)
                    fallback = z_d * self.th_std[None, :] + self.th_mean[None, :]
                span = hi - lo
                margin = 2e-3 * span
                fallback = np.clip(fallback, (lo + margin)[None, :], (hi - margin)[None, :])
                jitter = rng.uniform(-1.5e-3, 1.5e-3, size=(needed, self.d_theta)) * span[None, :]
                fallback = np.clip(fallback + jitter, lo[None, :], hi[None, :])
                collected.append(fallback)
            out[i] = np.concatenate(collected, axis=0)

        return out[0] if single else out


# ---------------------------------------------------------------------------
# 4. Simulation-Based Calibration (SBC) & TARP Coverage Tests
# ---------------------------------------------------------------------------


def sbc_rank_test(
    posterior_samples: np.ndarray,
    theta_true: np.ndarray,
    param_names: Sequence[str] | None = None,
    *,
    n_bins: int = 10,
) -> dict:
    """Talts et al. (2018) Simulation-Based Calibration (SBC) rank & marginal coverage test.

    Parameters
    ----------
    posterior_samples : `(N_test, N_samples, d_theta)` posterior draws for held-out mocks.
    theta_true : `(N_test, d_theta)` true parameter values.
    """
    samps = np.asarray(posterior_samples, dtype=np.float64)
    truth = np.asarray(theta_true, dtype=np.float64)
    n_test, n_s, d_th = samps.shape
    names = list(param_names) if param_names is not None else [f"theta_{i}" for i in range(d_th)]

    per_param = {}
    for j, name in enumerate(names):
        ranks = np.mean(samps[:, :, j] < truth[:, j : j + 1], axis=1)  # in [0, 1]
        ks_stat, ks_p = stats.kstest(ranks, "uniform")
        hist, edges = np.histogram(ranks, bins=int(n_bins), range=(0.0, 1.0))

        # Central 68% and 95% credible intervals
        q16, q84 = np.quantile(samps[:, :, j], [0.158655, 0.841345], axis=1)
        q025, q975 = np.quantile(samps[:, :, j], [0.025, 0.975], axis=1)
        cov68 = float(np.mean((truth[:, j] >= q16) & (truth[:, j] <= q84)))
        cov95 = float(np.mean((truth[:, j] >= q025) & (truth[:, j] <= q975)))

        post_mean = np.mean(samps[:, :, j], axis=1)
        post_std = np.maximum(np.std(samps[:, :, j], axis=1, ddof=1), 1e-30)
        z_scores = (post_mean - truth[:, j]) / post_std
        per_param[name] = {
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_p),
            "coverage_68": cov68,
            "coverage_95": cov95,
            "mean_bias": float(np.mean(post_mean - truth[:, j])),
            "mean_bias_sigma": float(np.mean(z_scores)),
            "se_bias_sigma": float(np.std(z_scores, ddof=1) / math.sqrt(n_test)),
            "rms_zscore": float(np.sqrt(np.mean(z_scores**2))),
            "mean_post_std": float(np.mean(post_std)),
            "rank_hist": hist.tolist(),
            "rank_edges": edges.tolist(),
        }

    return {"n_test": n_test, "n_samples": n_s, "per_param": per_param}


def tarp_coverage_test(
    posterior_samples: np.ndarray,
    theta_true: np.ndarray,
    *,
    alpha_grid: np.ndarray | None = None,
    n_ref_draws: int = 20,
    n_bootstrap: int = 100,
    seed: int = 0,
) -> dict:
    """TARP (Tests of Accuracy with Random Points; Lemos et al. 2023) joint coverage test.

    Necessary and sufficient diagnostic for posterior accuracy in arbitrary dimension.
    Detects under-coverage (overconfident posteriors, ECP < 1 - alpha), over-coverage
    (conservative posteriors, ECP > 1 - alpha), and systematic bias.
    """
    samps = np.asarray(posterior_samples, dtype=np.float64)  # (N_test, N_s, D)
    truth = np.asarray(theta_true, dtype=np.float64)  # (N_test, D)
    n_test, n_s, d_th = samps.shape

    cred = (
        np.linspace(0.0, 1.0, 21)
        if alpha_grid is None
        else np.asarray(alpha_grid, dtype=np.float64)
    )

    # Normalize to [0, 1]^D using truth range
    lo = np.min(truth, axis=0)
    span = np.maximum(np.max(truth, axis=0) - lo, 1e-12)
    samps_u = (samps - lo[None, None, :]) / span[None, None, :]
    truth_u = (truth - lo[None, :]) / span[None, :]

    rng = np.random.default_rng(int(seed))
    ecp_draws = np.zeros((int(n_ref_draws), cred.size), dtype=np.float64)
    f_first = None

    for r_idx in range(int(n_ref_draws)):
        refs = rng.uniform(0.0, 1.0, size=(n_test, d_th))
        d_samps = np.linalg.norm(samps_u - refs[:, None, :], axis=-1)  # (N_test, N_s)
        d_true = np.linalg.norm(truth_u - refs, axis=-1)  # (N_test,)
        f_vals = np.mean(d_samps < d_true[:, None], axis=1)  # (N_test,)
        if r_idx == 0:
            f_first = f_vals
        ecp_draws[r_idx] = np.mean(f_vals[:, None] < cred[None, :], axis=0)

    ecp_mean = np.mean(ecp_draws, axis=0)
    # Bootstrap uncertainty over test mocks (using averaged f_vals per mock across refs)
    rng_b = np.random.default_rng(int(seed) + 777)
    boot_ecp = np.zeros((int(n_bootstrap), cred.size), dtype=np.float64)
    assert f_first is not None
    for b in range(int(n_bootstrap)):
        idx = rng_b.integers(0, n_test, size=n_test)
        boot_ecp[b] = np.mean(f_first[idx, None] < cred[None, :], axis=0)
    ecp_std = np.std(boot_ecp, axis=0, ddof=1)

    ecp_68 = float(np.interp(0.6827, cred, ecp_mean))
    ecp_95 = float(np.interp(0.9545, cred, ecp_mean))
    iae = float(np.trapezoid(np.abs(ecp_mean - cred), cred))
    # Upper-half [0.5, 1.0] signed deviation: strictly negative for under-covering (overconfident)
    # U-shaped TARP curves and strictly positive for over-covering (conservative) bell-shaped curves.
    hi_mask = cred >= 0.5 - 1e-12
    signed_dev = float(2.0 * np.trapezoid(ecp_mean[hi_mask] - cred[hi_mask], cred[hi_mask]))
    ks_stat, ks_p = stats.kstest(f_first, "uniform")

    return {
        "n_test": n_test,
        "credibility_levels": cred.tolist(),
        "ecp_mean": ecp_mean.tolist(),
        "ecp_std": ecp_std.tolist(),
        "ecp_68": ecp_68,
        "ecp_95": ecp_95,
        "integrated_abs_error": iae,
        "signed_coverage_deviation": signed_dev,
        "ks_stat": float(ks_stat),
        "ks_pvalue": float(ks_p),
    }


def compare_sbi_vs_gaussian(
    sbi_samples: np.ndarray,
    gauss_samples: np.ndarray,
    theta_true: np.ndarray,
    param_names: Sequence[str] = ("S_8", "Omega_m"),
    *,
    seed: int = 0,
) -> dict:
    """Side-by-side SBI vs matched Gaussian-likelihood coverage, width, correlation & bias comparison."""
    s_sbi = np.asarray(sbi_samples, dtype=np.float64)
    s_gau = np.asarray(gauss_samples, dtype=np.float64)
    th = np.asarray(theta_true, dtype=np.float64)
    names = list(param_names)

    sbc_sbi = sbc_rank_test(s_sbi, th, names)
    sbc_gau = sbc_rank_test(s_gau, th, names)
    tarp_sbi = tarp_coverage_test(s_sbi, th, seed=seed)
    tarp_gau = tarp_coverage_test(s_gau, th, seed=seed)

    # Per-mock posterior widths, correlations, and 2D FoMs
    def _moments(samps):
        n_m = samps.shape[0]
        stds = np.std(samps, axis=1, ddof=1)  # (N, 2)
        corrs = np.zeros(n_m, dtype=np.float64)
        foms = np.zeros(n_m, dtype=np.float64)
        for i in range(n_m):
            c = np.cov(samps[i], rowvar=False)
            corrs[i] = c[0, 1] / max(math.sqrt(max(c[0, 0] * c[1, 1], 1e-30)), 1e-30)
            foms[i] = 1.0 / math.sqrt(max(float(np.linalg.det(c)), 1e-30))
        return stds, corrs, foms

    std_sbi, corr_sbi, fom_sbi = _moments(s_sbi)
    std_gau, corr_gau, fom_gau = _moments(s_gau)

    width_ratio = {
        names[j]: float(np.median(std_sbi[:, j] / np.maximum(std_gau[:, j], 1e-30)))
        for j in range(len(names))
    }

    return {
        "sbi_sbc": sbc_sbi,
        "gaussian_sbc": sbc_gau,
        "sbi_tarp": tarp_sbi,
        "gaussian_tarp": tarp_gau,
        "width_ratio_sbi_over_gaussian": width_ratio,
        "mean_corr_sbi": float(np.mean(corr_sbi)),
        "mean_corr_gaussian": float(np.mean(corr_gau)),
        "corr_ratio_sbi_over_gaussian": float(np.mean(corr_sbi) / (np.mean(corr_gau) if abs(np.mean(corr_gau)) > 1e-6 else 1.0)),
        "median_fom_sbi": float(np.median(fom_sbi)),
        "median_fom_gaussian": float(np.median(fom_gau)),
        "fom_ratio_sbi_over_gaussian": float(np.median(fom_sbi) / max(float(np.median(fom_gau)), 1e-30)),
    }


def posterior_summary_metrics(
    samples: np.ndarray,
    theta_true: np.ndarray,
    param_names: Sequence[str] = ("S_8", "Omega_m"),
) -> dict:
    """Compute empirical RMSE, median posterior width, epistemic ratio, correlation, and 2D FoM."""
    samps = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(theta_true, dtype=np.float64)
    n_m, _, d_th = samps.shape
    names = list(param_names)

    means = np.mean(samps, axis=1)
    stds = np.std(samps, axis=1, ddof=1)
    err = means - truth

    emp_rmse = {}
    med_std = {}
    epistemic_ratio = {}
    for j, nm in enumerate(names):
        rmse_j = float(np.sqrt(np.mean(err[:, j] ** 2)))
        mstd_j = float(np.median(stds[:, j]))
        emp_rmse[nm] = rmse_j
        med_std[nm] = mstd_j
        epistemic_ratio[nm] = float(mstd_j / max(rmse_j, 1e-30))

    corrs = np.zeros(n_m, dtype=np.float64)
    foms = np.zeros(n_m, dtype=np.float64)
    for i in range(n_m):
        c = np.cov(samps[i, :, :2], rowvar=False)
        corrs[i] = c[0, 1] / max(math.sqrt(max(c[0, 0] * c[1, 1], 1e-30)), 1e-30)
        foms[i] = 1.0 / math.sqrt(max(float(np.linalg.det(c)), 1e-30))

    return {
        "empirical_rmse": emp_rmse,
        "median_post_std": med_std,
        "epistemic_width_ratio": epistemic_ratio,
        "mean_corr": float(np.mean(corrs)),
        "median_fom_2d": float(np.median(foms)),
        "iqr_fom_2d": [float(np.quantile(foms, 0.25)), float(np.quantile(foms, 0.75))],
    }


def fit_multiparam_moped_compressor(
    theta_full_train: np.ndarray,
    data_train: np.ndarray,
    *,
    theta_fid: np.ndarray | None = None,
    n_cosmo: int = 2,
    degree: int = 1,
    ridge: float = 1e-2,
    lw_shrink: float = 0.05,
) -> dict:
    """Fit a multi-parameter (cosmology + nuisance) MOPED compressor strictly on training mocks.

    Fits a regularized polynomial mean emulator `mu(theta_full)` on `(theta_full_train, data_train)`,
    estimates the residual covariance `C_res` (with light correlation shrinkage toward identity
    for strict PSD conditioning), evaluates the analytical finite-difference Jacobian `J` at
    `theta_fid`, and computes both:
      1. `b_moped`: full `(P, D)` Gram-Schmidt MOPED compression matrix, and
      2. `b_marg_cosmo`: `(n_cosmo, D)` nuisance-marginalized cosmology MOPED matrix using
         `C_tot = C_res + J_nuis Sigma_nuis J_nuis^T` (Alsing & Wandelt 2019), which projects
         out linear nuisance degeneracies directly into high-SNR cosmology summaries.
    """
    th = np.asarray(theta_full_train, dtype=np.float64)
    y = np.asarray(data_train, dtype=np.float64)
    n_tr, n_p = th.shape
    emu = PolynomialMeanEmulator.fit(th, y, degree=int(degree), ridge=float(ridge))
    resid = y - emu.predict(th)
    d_mean = np.mean(y, axis=0)
    std_res = np.maximum(np.std(resid, axis=0, ddof=1), 1e-30)
    z_res = resid / std_res[None, :]
    r_emp = (z_res.T @ z_res) / max(n_tr - 1, 1)
    r_emp = 0.5 * (r_emp + r_emp.T)
    rho = float(np.clip(lw_shrink, 0.0, 1.0))
    r_shr = (1.0 - rho) * r_emp + rho * np.eye(y.shape[1], dtype=np.float64)
    r_shr = 0.5 * (r_shr + r_shr.T)
    cov_res = (r_shr * std_res[:, None]) * std_res[None, :]
    cov_res = 0.5 * (cov_res + cov_res.T)
    r_inv = np.linalg.pinv(r_shr, rcond=1e-10)
    prec_res = (r_inv / std_res[:, None]) / std_res[None, :]
    prec_res = 0.5 * (prec_res + prec_res.T)

    th0 = np.mean(th, axis=0) if theta_fid is None else np.asarray(theta_fid, dtype=np.float64)
    jac = np.zeros((y.shape[1], n_p), dtype=np.float64)
    for j in range(n_p):
        step = max(0.05 * float(np.std(th[:, j])), 1e-4)
        tp = th0.copy(); tp[j] += step
        tm = th0.copy(); tm[j] -= step
        jac[:, j] = (emu.predict(tp[None, :])[0] - emu.predict(tm[None, :])[0]) / (2.0 * step)

    b_mat, fisher_frac = moped_compression_matrix(jac, prec_res, cov=cov_res)

    # Nuisance-marginalized cosmology MOPED: C_tot = C_res + J_nuis Cov(theta_nuis) J_nuis^T
    nc = min(int(n_cosmo), n_p)
    if n_p > nc:
        j_cosmo = jac[:, :nc]
        j_nuis = jac[:, nc:]
        cov_nuis = np.cov(th[:, nc:], rowvar=False)
        if cov_nuis.ndim == 0:
            cov_nuis = np.array([[float(cov_nuis)]], dtype=np.float64)
        cov_tot = cov_res + j_nuis @ cov_nuis @ j_nuis.T
        cov_tot = 0.5 * (cov_tot + cov_tot.T)
        std_tot = np.sqrt(np.maximum(np.diag(cov_tot), 1e-30))
        r_tot = (cov_tot / std_tot[:, None]) / std_tot[None, :]
        r_tot_inv = np.linalg.pinv(0.5 * (r_tot + r_tot.T), rcond=1e-10)
        prec_tot = (r_tot_inv / std_tot[:, None]) / std_tot[None, :]
        prec_tot = 0.5 * (prec_tot + prec_tot.T)
        b_marg_cosmo, marg_frac = moped_compression_matrix(j_cosmo, prec_tot, cov=cov_tot)
    else:
        b_marg_cosmo, marg_frac = b_mat[:nc], fisher_frac[:nc]

    return {
        "b_moped": b_mat,
        "b_marg_cosmo": b_marg_cosmo,
        "fisher_preserved_frac": fisher_frac,
        "marg_cosmo_fisher_frac": marg_frac,
        "d_mean": d_mean,
        "std_res": std_res,
        "cov_res": cov_res,
        "prec_res": prec_res,
        "emulator": emu,
    }


# ---------------------------------------------------------------------------
# 5. Pure-JAX Rational-Quadratic Neural Spline Flow (RQ-NSF / MAF) NPE
# ---------------------------------------------------------------------------


def _rqs_params_from_raw(
    raw: jax.Array,
    n_bins: int,
    bound: float = 5.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_deriv: float = 1e-3,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Convert unconstrained raw parameters `(..., 3*K - 1)` to valid RQS knots & derivatives."""
    w_raw = raw[..., :n_bins]
    h_raw = raw[..., n_bins : 2 * n_bins]
    d_raw = raw[..., 2 * n_bins : 3 * n_bins - 1]

    widths = min_bin_width + (1.0 - min_bin_width * n_bins) * jax.nn.softmax(w_raw, axis=-1)
    widths = widths * (2.0 * bound)
    heights = min_bin_height + (1.0 - min_bin_height * n_bins) * jax.nn.softmax(h_raw, axis=-1)
    heights = heights * (2.0 * bound)

    zeros = jnp.zeros(widths.shape[:-1] + (1,), dtype=raw.dtype)
    cumwidths = jnp.concatenate([zeros, jnp.cumsum(widths, axis=-1)], axis=-1) - bound
    cumwidths = cumwidths.at[..., 0].set(-bound)
    cumwidths = cumwidths.at[..., -1].set(bound)

    cumheights = jnp.concatenate([zeros, jnp.cumsum(heights, axis=-1)], axis=-1) - bound
    cumheights = cumheights.at[..., 0].set(-bound)
    cumheights = cumheights.at[..., -1].set(bound)

    # Bias d_raw so zero-initialized network yields exact identity derivative = 1.0
    inv_sp_1 = math.log(math.expm1(1.0 - min_deriv))
    inner_derivs = min_deriv + jax.nn.softplus(d_raw + inv_sp_1)
    ones = jnp.ones(widths.shape[:-1] + (1,), dtype=raw.dtype)
    derivs = jnp.concatenate([ones, inner_derivs, ones], axis=-1)
    return cumwidths, widths, cumheights, heights, derivs


def _rqs_transform_1d(
    inputs: jax.Array,
    raw_params: jax.Array,
    n_bins: int,
    *,
    bound: float = 5.0,
    inverse: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Exact elementwise monotonic Rational-Quadratic Spline (Durkan et al. 2019).

    Parameters
    ----------
    inputs : `(...,)` scalar inputs.
    raw_params : `(..., 3*K - 1)` unconstrained spline parameters.
    inverse : if False computes forward `y = f(x)` and `log |dy/dx|`;
        if True computes exact analytical inverse `x = f^{-1}(y)` and `log |dx/dy|`.
    """
    cumw, widths, cumh, heights, derivs = _rqs_params_from_raw(raw_params, n_bins, bound=bound)
    inside = (inputs >= -bound) & (inputs <= bound)
    safe_in = jnp.where(inside, inputs, 0.0)

    if not inverse:
        # Locate bin k such that cumw[k] <= x < cumw[k+1]
        bin_idx = jnp.sum(safe_in[..., None] >= cumw[..., :-1], axis=-1) - 1
        bin_idx = jnp.clip(bin_idx, 0, n_bins - 1)
    else:
        bin_idx = jnp.sum(safe_in[..., None] >= cumh[..., :-1], axis=-1) - 1
        bin_idx = jnp.clip(bin_idx, 0, n_bins - 1)

    idx = bin_idx[..., None]
    xk = jnp.take_along_axis(cumw, idx, axis=-1)[..., 0]
    wk = jnp.take_along_axis(widths, idx, axis=-1)[..., 0]
    yk = jnp.take_along_axis(cumh, idx, axis=-1)[..., 0]
    hk = jnp.take_along_axis(heights, idx, axis=-1)[..., 0]
    dk = jnp.take_along_axis(derivs, idx, axis=-1)[..., 0]
    dk1 = jnp.take_along_axis(derivs, idx + 1, axis=-1)[..., 0]
    sk = hk / wk

    if not inverse:
        xi = jnp.clip((safe_in - xk) / wk, 0.0, 1.0)
        xi_1m = xi * (1.0 - xi)
        num = hk * (sk * xi * xi + dk * xi_1m)
        den = sk + (dk1 + dk - 2.0 * sk) * xi_1m
        out_in = yk + num / den
        d_num = sk * sk * (dk1 * xi * xi + 2.0 * sk * xi_1m + dk * (1.0 - xi) ** 2)
        log_det_in = jnp.log(jnp.maximum(d_num, 1e-12)) - 2.0 * jnp.log(jnp.maximum(den, 1e-12))
    else:
        dy = safe_in - yk
        a = hk * (sk - dk) + dy * (dk1 + dk - 2.0 * sk)
        b = hk * dk - dy * (dk1 + dk - 2.0 * sk)
        c = -sk * dy
        disc = jnp.sqrt(jnp.maximum(b * b - 4.0 * a * c, 0.0))
        xi = jnp.clip(2.0 * c / jnp.minimum(-b - disc, -1e-12), 0.0, 1.0)
        out_in = xk + xi * wk
        xi_1m = xi * (1.0 - xi)
        den = sk + (dk1 + dk - 2.0 * sk) * xi_1m
        d_num = sk * sk * (dk1 * xi * xi + 2.0 * sk * xi_1m + dk * (1.0 - xi) ** 2)
        log_det_in = -(jnp.log(jnp.maximum(d_num, 1e-12)) - 2.0 * jnp.log(jnp.maximum(den, 1e-12)))

    out = jnp.where(inside, out_in, inputs)
    log_det = jnp.where(inside, log_det_in, 0.0)
    return out, log_det


def _init_spline_flow(
    key: jax.Array,
    d_target: int,
    d_context: int,
    n_layers: int,
    n_bins: int,
    hidden_dims: Sequence[int],
) -> list[list[tuple[jax.Array, jax.Array]]]:
    """Initialize alternating coupling RQ-NSF layers as near-identity transforms."""
    n_params_per_dim = 3 * int(n_bins) - 1
    layer_params = []
    keys = jax.random.split(key, int(n_layers))
    for l_idx, k_l in enumerate(keys):
        # Mask selects dimensions held fixed as conditioner (alternating each layer)
        n_cond = int(np.sum((np.arange(d_target) % 2) == (l_idx % 2)))
        n_trans = d_target - n_cond
        d_in = n_cond + d_context
        d_out = n_trans * n_params_per_dim
        dims = [max(d_in, 1), *[int(h) for h in hidden_dims], d_out]
        mlp = _init_mlp(k_l, dims)
        # Zero-initialize last layer so the flow starts at the exact identity transform
        w_last, b_last = mlp[-1]
        mlp[-1] = (jnp.zeros_like(w_last), jnp.zeros_like(b_last))
        layer_params.append(mlp)
    return layer_params


def _fixed_orthogonal_rotations(d_target: int, n_layers: int) -> list[np.ndarray]:
    """Deterministic volume-preserving orthogonal rotations interleaved between spline pairs."""
    rots = []
    for l_idx in range(n_layers):
        if l_idx % 2 == 1 and d_target >= 2:
            # 45-degree Givens rotation across adjacent pairs so splines warp diagonal degeneracies
            ang = math.pi / 4.0 if (l_idx // 2) % 2 == 0 else -math.pi / 4.0
            c, s = math.cos(ang), math.sin(ang)
            r = np.eye(d_target, dtype=np.float32)
            offset = (l_idx // 2) % max(d_target - 1, 1)
            for i in range(offset, d_target - 1, 2):
                r[i, i] = c
                r[i, i + 1] = -s
                r[i + 1, i] = s
                r[i + 1, i + 1] = c
            rots.append(r)
        else:
            rots.append(np.eye(d_target, dtype=np.float32))
    return rots


def _spline_flow_forward(
    layer_params: list[list[tuple[jax.Array, jax.Array]]],
    u: jax.Array,
    context: jax.Array | None,
    n_bins: int,
    bound: float,
    rots: list[np.ndarray],
) -> tuple[jax.Array, jax.Array]:
    """Map target `u` -> base `z ~ N(0, I)` and return `(z, log |det dz/du|)`."""
    batch, d_target = u.shape
    z = u
    log_det_tot = jnp.zeros((batch,), dtype=u.dtype)
    n_p = 3 * int(n_bins) - 1

    for l_idx, mlp in enumerate(layer_params):
        cond_idx = np.flatnonzero((np.arange(d_target) % 2) == (l_idx % 2))
        trans_idx = np.flatnonzero((np.arange(d_target) % 2) != (l_idx % 2))
        z_cond = z[:, cond_idx]
        z_trans = z[:, trans_idx]
        inp = z_cond if context is None else jnp.concatenate([z_cond, context], axis=-1)
        raw = _mlp_forward(mlp, inp).reshape(batch, trans_idx.size, n_p)
        z_trans_new, ld = _rqs_transform_1d(z_trans, raw, n_bins, bound=bound, inverse=False)
        z = z.at[:, trans_idx].set(z_trans_new)
        log_det_tot = log_det_tot + jnp.sum(ld, axis=-1)
        r_mat = jnp.asarray(rots[l_idx], dtype=u.dtype)
        z = z @ r_mat.T
    return z, log_det_tot


def _spline_flow_inverse(
    layer_params: list[list[tuple[jax.Array, jax.Array]]],
    z: jax.Array,
    context: jax.Array | None,
    n_bins: int,
    bound: float,
    rots: list[np.ndarray],
) -> tuple[jax.Array, jax.Array]:
    """Exact analytical inverse mapping base `z ~ N(0, I)` -> target `u` and `log |det du/dz|`."""
    batch, d_target = z.shape
    u = z
    log_det_tot = jnp.zeros((batch,), dtype=z.dtype)
    n_p = 3 * int(n_bins) - 1

    for l_idx in range(len(layer_params) - 1, -1, -1):
        r_mat = jnp.asarray(rots[l_idx], dtype=z.dtype)
        u = u @ r_mat  # inverse of u @ R^T is u @ R
        mlp = layer_params[l_idx]
        cond_idx = np.flatnonzero((np.arange(d_target) % 2) == (l_idx % 2))
        trans_idx = np.flatnonzero((np.arange(d_target) % 2) != (l_idx % 2))
        u_cond = u[:, cond_idx]
        u_trans = u[:, trans_idx]
        inp = u_cond if context is None else jnp.concatenate([u_cond, context], axis=-1)
        raw = _mlp_forward(mlp, inp).reshape(batch, trans_idx.size, n_p)
        u_trans_new, ld = _rqs_transform_1d(u_trans, raw, n_bins, bound=bound, inverse=True)
        u = u.at[:, trans_idx].set(u_trans_new)
        log_det_tot = log_det_tot + jnp.sum(ld, axis=-1)
    return u, log_det_tot


def _spline_flow_log_prob(
    layer_params: list[list[tuple[jax.Array, jax.Array]]],
    u: jax.Array,
    context: jax.Array | None,
    n_bins: int,
    bound: float,
    rots: list[np.ndarray],
) -> jax.Array:
    """Exact log density `log q(u | context)` under standard normal base."""
    d_target = u.shape[-1]
    z, log_det = _spline_flow_forward(layer_params, u, context, n_bins, bound, rots)
    log_base = -0.5 * (d_target * math.log(2.0 * math.pi) + jnp.sum(z * z, axis=-1))
    return log_base + log_det


@dataclass
class ConditionalSplineFlowEnsemble:
    """Pure-JAX ensemble of conditional Rational-Quadratic Neural Spline Flows (RQ-NSF) for NPE.

    Models arbitrary non-Gaussian, skewed, curved, and bounded posteriors `q(theta | x)` with
    exact analytical forward log-density and exact 1-pass inverse sampling.

    When `use_logit_prior=True`, parameters are mapped through a smooth bounded logit
    bijection `u = logit((theta - lo) / (hi - lo))` with exact Jacobian correction so all
    drawn samples lie strictly inside `prior_bounds` with zero rejection or boundary leakage.
    """

    members: list[list[list[tuple[np.ndarray, np.ndarray]]]]
    x_mean: np.ndarray
    x_std: np.ndarray
    th_mean: np.ndarray
    th_std: np.ndarray
    n_layers: int
    n_bins: int
    bound: float
    d_theta: int
    prior_bounds: tuple[tuple[float, float], ...]
    val_losses: list[float]
    use_logit_prior: bool = False
    logit_eps: float = 1e-4

    @staticmethod
    def _to_unconstrained(
        theta: np.ndarray,
        prior_bounds: Sequence[tuple[float, float]],
        *,
        use_logit: bool,
        eps: float = 1e-4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map physical `theta` to unconstrained space and return `(u_raw, log|du/dtheta|)`."""
        th = np.asarray(theta, dtype=np.float64)
        if not use_logit:
            return th, np.zeros(th.shape[0], dtype=np.float64)
        lo = np.array([b[0] for b in prior_bounds], dtype=np.float64)
        hi = np.array([b[1] for b in prior_bounds], dtype=np.float64)
        span = np.maximum(hi - lo, 1e-12)
        p = np.clip((th - lo[None, :]) / span[None, :], float(eps), 1.0 - float(eps))
        u = np.log(p) - np.log1p(-p)
        log_jac = -np.sum(np.log(span[None, :]) + np.log(p) + np.log1p(-p), axis=-1)
        return u, log_jac

    @staticmethod
    def _from_unconstrained(
        u_raw: np.ndarray,
        prior_bounds: Sequence[tuple[float, float]],
        *,
        use_logit: bool,
    ) -> np.ndarray:
        """Inverse map from unconstrained space back to physical `theta`."""
        u = np.asarray(u_raw, dtype=np.float64)
        if not use_logit:
            return u
        lo = np.array([b[0] for b in prior_bounds], dtype=np.float64)
        hi = np.array([b[1] for b in prior_bounds], dtype=np.float64)
        span = np.maximum(hi - lo, 1e-12)
        u_clip = np.clip(u, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-u_clip))
        return lo[None, :] + p * span[None, :]

    @classmethod
    def train(
        cls,
        x_train: np.ndarray,
        theta_train: np.ndarray,
        x_val: np.ndarray,
        theta_val: np.ndarray,
        prior_bounds: Sequence[tuple[float, float]],
        *,
        n_ensemble: int = 8,
        n_layers: int = 6,
        n_bins: int = 8,
        bound: float = 5.0,
        hidden_dims: Sequence[int] = (64, 64),
        n_epochs: int = 600,
        batch_size: int = 128,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-3,
        patience: int = 70,
        use_logit_prior: bool = False,
        logit_eps: float = 1e-4,
        seed: int = 42,
    ) -> ConditionalSplineFlowEnsemble:
        """Train an ensemble of conditional RQ-NSF normalizing flows with early stopping."""
        xt = np.asarray(x_train, dtype=np.float32)
        xv = np.asarray(x_val, dtype=np.float32)
        pb = tuple((float(a), float(b)) for a, b in prior_bounds)

        u_tr_raw, _ = cls._to_unconstrained(theta_train, pb, use_logit=bool(use_logit_prior), eps=float(logit_eps))
        u_va_raw, log_jac_va = cls._to_unconstrained(theta_val, pb, use_logit=bool(use_logit_prior), eps=float(logit_eps))
        tt = u_tr_raw.astype(np.float32)
        tv = u_va_raw.astype(np.float32)

        x_mean = np.mean(xt, axis=0)
        x_std = np.maximum(np.std(xt, axis=0), 1e-6)
        th_mean = np.mean(tt, axis=0)
        th_std = np.maximum(np.std(tt, axis=0), 1e-6)
        log_jac_std = float(np.sum(np.log(th_std.astype(np.float64))))
        mean_val_jac_phys = float(np.mean(log_jac_va)) - log_jac_std

        xt_s = jnp.asarray((xt - x_mean[None, :]) / x_std[None, :], dtype=jnp.float32)
        tt_s = jnp.asarray((tt - th_mean[None, :]) / th_std[None, :], dtype=jnp.float32)
        xv_s = jnp.asarray((xv - x_mean[None, :]) / x_std[None, :], dtype=jnp.float32)
        tv_s = jnp.asarray((tv - th_mean[None, :]) / th_std[None, :], dtype=jnp.float32)

        n_tr, d_x = xt.shape
        d_th = tt.shape[1]
        rots = _fixed_orthogonal_rotations(d_th, int(n_layers))

        steps_per_epoch = max(n_tr // int(batch_size), 1)
        total_steps = int(n_epochs) * steps_per_epoch
        schedule = optax.cosine_decay_schedule(init_value=float(lr), decay_steps=max(total_steps, 1), alpha=0.05)
        optimizer = optax.chain(
            optax.clip_by_global_norm(5.0),
            optax.adamw(learning_rate=schedule, weight_decay=float(weight_decay)),
        )

        @jax.jit
        def _loss_fn(p, bx, bth):
            return -jnp.mean(_spline_flow_log_prob(p, bth, bx, int(n_bins), float(bound), rots))

        @jax.jit
        def _step(p, opt_state, bx, bth):
            loss, grads = jax.value_and_grad(_loss_fn)(p, bx, bth)
            updates, opt_state = optimizer.update(grads, opt_state, p)
            p = optax.apply_updates(p, updates)
            return p, opt_state, loss

        members: list[list[list[tuple[np.ndarray, np.ndarray]]]] = []
        val_losses: list[float] = []
        rng_np = np.random.default_rng(int(seed))

        for m_idx in range(int(n_ensemble)):
            key = jax.random.key(int(seed) + 1009 * m_idx)
            p = _init_spline_flow(key, d_th, d_x, int(n_layers), int(n_bins), hidden_dims)
            opt_state = optimizer.init(p)
            best_val = float("inf")
            best_p = p
            no_imp = 0

            for _epoch in range(int(n_epochs)):
                perm = rng_np.permutation(n_tr)
                for start in range(0, n_tr, int(batch_size)):
                    idx = perm[start : start + int(batch_size)]
                    if idx.size < 8:
                        continue
                    p, opt_state, _ = _step(p, opt_state, xt_s[idx], tt_s[idx])

                vloss = float(_loss_fn(p, xv_s, tv_s))
                if vloss < best_val - 1e-5:
                    best_val = vloss
                    best_p = jax.tree_util.tree_map(lambda a: a.copy(), p)
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= int(patience):
                        break

            members.append([[(np.asarray(w), np.asarray(b)) for w, b in mlp] for mlp in best_p])
            # Store validation NLL in consistent physical parameter units when logit transform is used
            val_losses.append(best_val - mean_val_jac_phys if use_logit_prior else best_val)

        return cls(
            members=members,
            x_mean=x_mean.astype(np.float64),
            x_std=x_std.astype(np.float64),
            th_mean=th_mean.astype(np.float64),
            th_std=th_std.astype(np.float64),
            n_layers=int(n_layers),
            n_bins=int(n_bins),
            bound=float(bound),
            d_theta=d_th,
            prior_bounds=pb,
            val_losses=val_losses,
            use_logit_prior=bool(use_logit_prior),
            logit_eps=float(logit_eps),
        )

    def _temperature_vec(self, temperature: float | Sequence[float]) -> np.ndarray:
        """Broadcast scalar or per-dimension positive latent temperature to `(d_theta,)`."""
        t = np.asarray(temperature, dtype=np.float64)
        if t.ndim == 0:
            t_vec = np.full((self.d_theta,), float(t), dtype=np.float64)
        else:
            t_vec = np.asarray(t, dtype=np.float64).reshape(-1)
            if t_vec.size != self.d_theta:
                raise ValueError(f"Expected temperature of length {self.d_theta}, got {t_vec.size}")
        if np.any(t_vec <= 0.0) or not np.all(np.isfinite(t_vec)):
            raise ValueError(f"Temperature must be strictly positive and finite, got {t_vec}")
        return t_vec

    def log_prob(
        self,
        x_obs: np.ndarray,
        theta: np.ndarray,
        *,
        temperature: float | Sequence[float] = 1.0,
    ) -> np.ndarray:
        """Evaluate exact ensemble mixture log posterior `log q_tau(theta | x_obs)` in physical units."""
        x_arr = np.atleast_2d(np.asarray(x_obs, dtype=np.float64))
        th_arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        t_vec = self._temperature_vec(temperature)
        t_j = jnp.asarray(t_vec, dtype=jnp.float32)
        u_raw, log_jac_u = self._to_unconstrained(
            th_arr, self.prior_bounds, use_logit=self.use_logit_prior, eps=self.logit_eps
        )
        x_s = jnp.asarray((x_arr - self.x_mean[None, :]) / self.x_std[None, :], dtype=jnp.float32)
        th_s = jnp.asarray((u_raw - self.th_mean[None, :]) / self.th_std[None, :], dtype=jnp.float32)
        rots = _fixed_orthogonal_rotations(self.d_theta, self.n_layers)
        log_jac_std = float(np.sum(np.log(self.th_std)))
        log_norm_const = -0.5 * (
            self.d_theta * math.log(2.0 * math.pi) + 2.0 * float(np.sum(np.log(t_vec)))
        )

        lps = []
        for m in self.members:
            p_j = [[(jnp.asarray(w), jnp.asarray(b)) for w, b in mlp] for mlp in m]
            z, log_det = _spline_flow_forward(p_j, th_s, x_s, self.n_bins, self.bound, rots)
            z_scaled = z / t_j[None, :]
            lp = log_norm_const - 0.5 * jnp.sum(z_scaled * z_scaled, axis=-1) + log_det
            lps.append(np.asarray(lp, dtype=np.float64) - log_jac_std + log_jac_u)
        lp_stack = np.stack(lps, axis=0)  # (K, N)
        m_max = np.max(lp_stack, axis=0)
        return m_max + np.log(np.mean(np.exp(lp_stack - m_max[None, :]), axis=0))

    def sample(
        self,
        x_obs: np.ndarray,
        *,
        n_samples: int = 2000,
        seed: int = 0,
        enforce_prior: bool = True,
        temperature: float | Sequence[float] = 1.0,
    ) -> np.ndarray:
        """Draw `n_samples` i.i.d. posterior samples per observation in `x_obs` via exact inverse flow."""
        x_arr = np.asarray(x_obs, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            x_arr = x_arr[None, :]
        x_s = jnp.asarray((x_arr - self.x_mean[None, :]) / self.x_std[None, :], dtype=jnp.float32)
        t_vec = self._temperature_vec(temperature).astype(np.float32)

        n_obs = x_arr.shape[0]
        k_ens = len(self.members)
        rots = _fixed_orthogonal_rotations(self.d_theta, self.n_layers)
        members_j = [[[(jnp.asarray(w), jnp.asarray(b)) for w, b in mlp] for mlp in m] for m in self.members]

        @jax.jit
        def _inv_member(p_j, z_b, x_b):
            u_b, _ = _spline_flow_inverse(p_j, z_b, x_b, self.n_bins, self.bound, rots)
            return u_b

        rng = np.random.default_rng(int(seed))
        lo = np.array([b[0] for b in self.prior_bounds], dtype=np.float64)
        hi = np.array([b[1] for b in self.prior_bounds], dtype=np.float64)
        out = np.zeros((n_obs, int(n_samples), self.d_theta), dtype=np.float64)

        # Draw a generous oversampled batch across all observations in parallel per ensemble member
        oversample = 1.05 if self.use_logit_prior else 1.6
        per_mem = int(math.ceil(oversample * int(n_samples) / k_ens)) + 32
        draws_all = []
        for m_idx in range(k_ens):
            z_np = (rng.normal(0.0, 1.0, size=(n_obs * per_mem, self.d_theta)) * t_vec[None, :]).astype(np.float32)
            x_rep = jnp.repeat(x_s, per_mem, axis=0)
            u_m = np.asarray(_inv_member(members_j[m_idx], jnp.asarray(z_np), x_rep), dtype=np.float64)
            u_phys = u_m * self.th_std[None, :] + self.th_mean[None, :]
            th_m = self._from_unconstrained(u_phys, self.prior_bounds, use_logit=self.use_logit_prior)
            draws_all.append(th_m.reshape(n_obs, per_mem, self.d_theta))
        pool = np.concatenate(draws_all, axis=1)  # (N_obs, k_ens * per_mem, D)

        for i in range(n_obs):
            cand = pool[i]
            perm = rng.permutation(cand.shape[0])
            cand = cand[perm]
            if enforce_prior and not self.use_logit_prior:
                in_box = np.all((cand >= lo[None, :]) & (cand <= hi[None, :]), axis=1)
                cand = cand[in_box]
            if cand.shape[0] >= int(n_samples):
                out[i] = cand[: int(n_samples)]
            else:
                # Extra rejection rounds if observation sits right against a prior boundary
                collected = [cand] if cand.shape[0] > 0 else []
                needed = int(n_samples) - cand.shape[0]
                for _ in range(12):
                    if needed <= 0:
                        break
                    n_try = max(int(needed * 2.5), 256)
                    m_pick = int(rng.integers(0, k_ens))
                    z_try = jnp.asarray(
                        rng.normal(0.0, 1.0, size=(n_try, self.d_theta)) * t_vec[None, :],
                        dtype=jnp.float32,
                    )
                    x_try = jnp.repeat(x_s[i : i + 1], n_try, axis=0)
                    u_try = np.asarray(_inv_member(members_j[m_pick], z_try, x_try), dtype=np.float64)
                    u_try_phys = u_try * self.th_std[None, :] + self.th_mean[None, :]
                    th_try = self._from_unconstrained(u_try_phys, self.prior_bounds, use_logit=self.use_logit_prior)
                    if enforce_prior and not self.use_logit_prior:
                        in_box = np.all((th_try >= lo[None, :]) & (th_try <= hi[None, :]), axis=1)
                        th_try = th_try[in_box]
                    if th_try.shape[0] > 0:
                        take = min(th_try.shape[0], needed)
                        collected.append(th_try[:take])
                        needed -= take
                if needed > 0:
                    # Clip actual unrejected flow draws to prior box with tiny jitter so extreme
                    # OOD observations never collapse to zero variance (std = 0).
                    raw_pool = pool[i]
                    idx_f = rng.integers(0, raw_pool.shape[0], size=needed)
                    span = hi - lo
                    margin = 2e-3 * span
                    clipped = np.clip(raw_pool[idx_f], (lo + margin)[None, :], (hi - margin)[None, :])
                    jitter = rng.uniform(-1.5e-3, 1.5e-3, size=(needed, self.d_theta)) * span[None, :]
                    fallback = np.clip(clipped + jitter, lo[None, :], hi[None, :])
                    collected.append(fallback)
                out[i] = np.concatenate(collected, axis=0)

        return out[0] if single else out


def calibrate_flow_temperature_tarp(
    flow: ConditionalSplineFlowEnsemble,
    x_val: np.ndarray,
    theta_val: np.ndarray,
    *,
    param_names: Sequence[str] = ("S_8", "Omega_m"),
    temp_grid: Sequence[float] | np.ndarray | None = None,
    n_samples: int = 1000,
    max_epistemic_width: float = 1.10,
    seed: int = 0,
) -> dict:
    """Strictly validation-only post-hoc latent-temperature calibration for joint TARP closure.

    Scans scalar base-distribution temperatures `tau` (`z ~ N(0, tau^2 I)`) on the held-out
    validation set `(x_val, theta_val)` and selects the `tau*` minimizing joint TARP
    calibration error (`IAE + 0.5 |ecp_68 - 0.6827| + 0.5 |ecp_95 - 0.9545|`) subject to
    keeping the validation epistemic width ratio `<= max_epistemic_width` (when feasible).
    Never touches test data.
    """
    grid = (
        np.linspace(0.86, 1.28, 22)
        if temp_grid is None
        else np.asarray(temp_grid, dtype=np.float64)
    )
    x_va = np.asarray(x_val, dtype=np.float64)
    th_va = np.asarray(theta_val, dtype=np.float64)
    scan: list[dict] = []

    for tau in grid:
        tau_f = float(tau)
        samps = flow.sample(x_va, n_samples=int(n_samples), seed=int(seed), temperature=tau_f)
        tarp = tarp_coverage_test(samps, th_va, seed=int(seed) + 17)
        met = posterior_summary_metrics(samps, th_va, param_names)
        val_nll = float(-np.mean(flow.log_prob(x_va, th_va, temperature=tau_f)))
        max_ep = max(float(v) for v in met["epistemic_width_ratio"].values())
        cal_obj = (
            float(tarp["integrated_abs_error"])
            + 0.5 * abs(float(tarp["ecp_68"]) - 0.6827)
            + 0.5 * abs(float(tarp["ecp_95"]) - 0.9545)
        )
        scan.append({
            "temperature": tau_f,
            "val_nll_physical": val_nll,
            "iae": float(tarp["integrated_abs_error"]),
            "ecp_68": float(tarp["ecp_68"]),
            "ecp_95": float(tarp["ecp_95"]),
            "ks_pvalue": float(tarp["ks_pvalue"]),
            "max_epistemic_width": max_ep,
            "epistemic_width_ratio": met["epistemic_width_ratio"],
            "cal_objective": cal_obj,
            "feasible": bool(max_ep <= float(max_epistemic_width)),
        })

    feasible = [row for row in scan if row["feasible"]]
    pool = feasible if feasible else scan
    best = min(pool, key=lambda r: (r["cal_objective"], r["val_nll_physical"]))
    raw_idx = int(np.argmin(np.abs(np.asarray([r["temperature"] for r in scan]) - 1.0)))
    return {
        "best_temperature": float(best["temperature"]),
        "feasible_found": bool(len(feasible) > 0),
        "max_epistemic_width_cap": float(max_epistemic_width),
        "val_raw": scan[raw_idx],
        "val_calibrated": best,
        "scan": scan,
    }


@dataclass
class MarginalSplineFlow:
    """Unconditional pure-JAX Rational-Quadratic Neural Spline Flow `p(x)` for OOD density scoring."""

    layer_params: list[list[tuple[np.ndarray, np.ndarray]]]
    x_mean: np.ndarray
    x_std: np.ndarray
    n_layers: int
    n_bins: int
    bound: float
    d_x: int
    val_loss: float

    @classmethod
    def train(
        cls,
        x_train: np.ndarray,
        x_val: np.ndarray,
        *,
        n_layers: int = 4,
        n_bins: int = 8,
        bound: float = 6.0,
        hidden_dims: Sequence[int] = (64, 64),
        n_epochs: int = 400,
        batch_size: int = 128,
        lr: float = 2e-3,
        weight_decay: float = 1e-3,
        patience: int = 50,
        seed: int = 101,
    ) -> MarginalSplineFlow:
        """Train an unconditional RQ-NSF density estimator `p(x)` strictly on in-distribution mocks."""
        xt = np.asarray(x_train, dtype=np.float32)
        xv = np.asarray(x_val, dtype=np.float32)
        if xt.shape[1] < 2:
            raise ValueError(f"MarginalSplineFlow requires d_x >= 2, got {xt.shape[1]}")

        x_mean = np.mean(xt, axis=0)
        x_std = np.maximum(np.std(xt, axis=0), 1e-6)
        xt_s = jnp.asarray((xt - x_mean[None, :]) / x_std[None, :], dtype=jnp.float32)
        xv_s = jnp.asarray((xv - x_mean[None, :]) / x_std[None, :], dtype=jnp.float32)

        n_tr, d_x = xt.shape
        rots = _fixed_orthogonal_rotations(d_x, int(n_layers))

        steps_per_epoch = max(n_tr // int(batch_size), 1)
        total_steps = int(n_epochs) * steps_per_epoch
        schedule = optax.cosine_decay_schedule(init_value=float(lr), decay_steps=max(total_steps, 1), alpha=0.05)
        optimizer = optax.chain(
            optax.clip_by_global_norm(5.0),
            optax.adamw(learning_rate=schedule, weight_decay=float(weight_decay)),
        )

        @jax.jit
        def _loss_fn(p, bx):
            return -jnp.mean(_spline_flow_log_prob(p, bx, None, int(n_bins), float(bound), rots))

        @jax.jit
        def _step(p, opt_state, bx):
            loss, grads = jax.value_and_grad(_loss_fn)(p, bx)
            updates, opt_state = optimizer.update(grads, opt_state, p)
            p = optax.apply_updates(p, updates)
            return p, opt_state, loss

        key = jax.random.key(int(seed))
        p = _init_spline_flow(key, d_x, 0, int(n_layers), int(n_bins), hidden_dims)
        opt_state = optimizer.init(p)
        best_val = float("inf")
        best_p = p
        no_imp = 0
        rng_np = np.random.default_rng(int(seed))

        for _epoch in range(int(n_epochs)):
            perm = rng_np.permutation(n_tr)
            for start in range(0, n_tr, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                if idx.size < 8:
                    continue
                p, opt_state, _ = _step(p, opt_state, xt_s[idx])

            vloss = float(_loss_fn(p, xv_s))
            if vloss < best_val - 1e-5:
                best_val = vloss
                best_p = jax.tree_util.tree_map(lambda a: a.copy(), p)
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= int(patience):
                    break

        return cls(
            layer_params=[[(np.asarray(w), np.asarray(b)) for w, b in mlp] for mlp in best_p],
            x_mean=x_mean.astype(np.float64),
            x_std=x_std.astype(np.float64),
            n_layers=int(n_layers),
            n_bins=int(n_bins),
            bound=float(bound),
            d_x=d_x,
            val_loss=best_val,
        )

    def log_prob(self, x_obs: np.ndarray) -> np.ndarray:
        """Evaluate exact marginal log-density `log p(x)` (higher = more in-distribution)."""
        x_arr = np.atleast_2d(np.asarray(x_obs, dtype=np.float64))
        x_s = jnp.asarray((x_arr - self.x_mean[None, :]) / self.x_std[None, :], dtype=jnp.float32)
        rots = _fixed_orthogonal_rotations(self.d_x, self.n_layers)
        p_j = [[(jnp.asarray(w), jnp.asarray(b)) for w, b in mlp] for mlp in self.layer_params]
        lp = _spline_flow_log_prob(p_j, x_s, None, self.n_bins, self.bound, rots)
        log_jac_std = float(np.sum(np.log(self.x_std)))
        return np.asarray(lp, dtype=np.float64) - log_jac_std


# ---------------------------------------------------------------------------
# 6. Lightweight Nonlinear Neural Summary Compressor (Strict Train/Val Split)
# ---------------------------------------------------------------------------


@dataclass
class NeuralSummaryCompressor:
    """Pure-JAX nonlinear MLP summary compressor trained strictly on training mocks.

    Learns a low-dimensional nonlinear bottleneck `z = f_phi(d)` optimized via heteroscedastic
    Gaussian NLL on target parameters `theta` with strong weight decay and validation early
    stopping, extracting nonlinear and beyond-2pt information missed by linear MOPED.
    """

    encoder_params: list[tuple[np.ndarray, np.ndarray]]
    head_params: tuple[np.ndarray, np.ndarray]
    d_mean: np.ndarray
    d_std: np.ndarray
    th_mean: np.ndarray
    th_std: np.ndarray
    d_summary: int
    val_loss: float

    @classmethod
    def train(
        cls,
        data_train: np.ndarray,
        theta_train: np.ndarray,
        data_val: np.ndarray,
        theta_val: np.ndarray,
        *,
        d_summary: int = 4,
        hidden_dims: Sequence[int] = (128, 64),
        n_epochs: int = 400,
        batch_size: int = 128,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-2,
        patience: int = 50,
        seed: int = 77,
    ) -> NeuralSummaryCompressor:
        """Train nonlinear summary compressor with AdamW + cosine decay + early stopping."""
        dt = np.asarray(data_train, dtype=np.float32)
        tt = np.asarray(theta_train, dtype=np.float32)
        dv = np.asarray(data_val, dtype=np.float32)
        tv = np.asarray(theta_val, dtype=np.float32)

        d_mean = np.mean(dt, axis=0)
        d_std = np.maximum(np.std(dt, axis=0), 1e-6)
        th_mean = np.mean(tt, axis=0)
        th_std = np.maximum(np.std(tt, axis=0), 1e-6)

        dt_s = jnp.asarray((dt - d_mean[None, :]) / d_std[None, :], dtype=jnp.float32)
        tt_s = jnp.asarray((tt - th_mean[None, :]) / th_std[None, :], dtype=jnp.float32)
        dv_s = jnp.asarray((dv - d_mean[None, :]) / d_std[None, :], dtype=jnp.float32)
        tv_s = jnp.asarray((tv - th_mean[None, :]) / th_std[None, :], dtype=jnp.float32)

        n_tr, d_in = dt.shape
        d_th = tt.shape[1]
        key = jax.random.key(int(seed))
        k1, k2 = jax.random.split(key)
        enc_dims = [d_in, *[int(h) for h in hidden_dims], int(d_summary)]
        enc = _init_mlp(k1, enc_dims)
        head = _init_mlp(k2, [int(d_summary), 2 * d_th])[0]
        params = (enc, head)

        steps_per_epoch = max(n_tr // int(batch_size), 1)
        total_steps = int(n_epochs) * steps_per_epoch
        schedule = optax.cosine_decay_schedule(init_value=float(lr), decay_steps=max(total_steps, 1), alpha=0.05)
        optimizer = optax.chain(
            optax.clip_by_global_norm(5.0),
            optax.adamw(learning_rate=schedule, weight_decay=float(weight_decay)),
        )
        opt_state = optimizer.init(params)

        @jax.jit
        def _loss_fn(p, bd, bth):
            enc_p, (wh, bh) = p
            z = _mlp_forward(enc_p, bd)
            out = z @ wh + bh
            mu = out[:, :d_th]
            log_sig = jnp.clip(out[:, d_th:], -4.0, 2.0)
            inv_var = jnp.exp(-2.0 * log_sig)
            nll = 0.5 * jnp.mean((bth - mu) ** 2 * inv_var + 2.0 * log_sig)
            return nll

        @jax.jit
        def _step(p, os, bd, bth):
            loss, grads = jax.value_and_grad(_loss_fn)(p, bd, bth)
            updates, os = optimizer.update(grads, os, p)
            p = optax.apply_updates(p, updates)
            return p, os, loss

        best_val = float("inf")
        best_p = params
        no_imp = 0
        rng_np = np.random.default_rng(int(seed))

        for _epoch in range(int(n_epochs)):
            perm = rng_np.permutation(n_tr)
            for start in range(0, n_tr, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                if idx.size < 8:
                    continue
                params, opt_state, _ = _step(params, opt_state, dt_s[idx], tt_s[idx])

            vloss = float(_loss_fn(params, dv_s, tv_s))
            if vloss < best_val - 1e-5:
                best_val = vloss
                best_p = jax.tree_util.tree_map(lambda a: a.copy(), params)
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= int(patience):
                    break

        enc_best, (wh_b, bh_b) = best_p
        return cls(
            encoder_params=[(np.asarray(w), np.asarray(b)) for w, b in enc_best],
            head_params=(np.asarray(wh_b), np.asarray(bh_b)),
            d_mean=d_mean.astype(np.float64),
            d_std=d_std.astype(np.float64),
            th_mean=th_mean.astype(np.float64),
            th_std=th_std.astype(np.float64),
            d_summary=int(d_summary),
            val_loss=best_val,
        )

    def compress(self, data: np.ndarray) -> np.ndarray:
        """Return `(N, d_summary)` nonlinear summary embeddings for `data`."""
        d_arr = np.atleast_2d(np.asarray(data, dtype=np.float64))
        d_s = jnp.asarray((d_arr - self.d_mean[None, :]) / self.d_std[None, :], dtype=jnp.float32)
        enc_j = [(jnp.asarray(w), jnp.asarray(b)) for w, b in self.encoder_params]
        return np.asarray(_mlp_forward(enc_j, d_s), dtype=np.float64)


# ---------------------------------------------------------------------------
# 7. Automated Pre-Unblinding OOD / Model-Misspecification Guard
# ---------------------------------------------------------------------------


def compute_roc_metrics(in_scores: np.ndarray, ood_scores: np.ndarray, *, target_fpr: float = 0.05) -> dict:
    """Compute exact AUROC and TPR at `target_fpr` (higher score = more anomalous/OOD)."""
    s_in = np.asarray(in_scores, dtype=np.float64)
    s_ood = np.asarray(ood_scores, dtype=np.float64)
    n_in = s_in.size
    n_ood = s_ood.size
    if n_in == 0 or n_ood == 0:
        raise ValueError("Both in_scores and ood_scores must be non-empty.")

    # Exact Mann-Whitney U AUROC (handles ties cleanly)
    diff = s_ood[:, None] - s_in[None, :]
    auroc = float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))

    # Empirical threshold at (1 - target_fpr) quantile of in-distribution scores
    thresh = float(np.quantile(s_in, 1.0 - float(target_fpr)))
    fpr_emp = float(np.mean(s_in > thresh))
    tpr_at_fpr = float(np.mean(s_ood > thresh))
    return {
        "auroc": auroc,
        "tpr_at_target_fpr": tpr_at_fpr,
        "empirical_fpr": fpr_emp,
        "threshold": thresh,
        "in_median": float(np.median(s_in)),
        "ood_median": float(np.median(s_ood)),
    }


@dataclass
class PreUnblindingOODGuard:
    """Automated zero-shot pre-unblinding OOD / model-misspecification guard.

    Combines three complementary in-distribution-only anomaly statistics:
      1. Compressed-space Mahalanobis distance `d_maha(x)` (captures out-of-prior summary excursions),
      2. Marginal normalizing-flow negative log-density `-log p(x)` (captures off-manifold density drops),
      3. Posterior-predictive whitened `chi2` + energy-distance check `E(d_obs, p(d | theta_post))`
         (captures internal cross-probe inconsistencies induced by unmodeled systematics).

    All parameters and `5%` FPR decision thresholds are calibrated strictly on in-distribution
    training + validation mocks (zero exposure to any misspecified data).
    """

    x_mean: np.ndarray
    x_prec: np.ndarray
    marginal_flow: MarginalSplineFlow
    ppc_mean_emu: PolynomialMeanEmulator
    ppc_cov_chol: np.ndarray
    ppc_prec: np.ndarray
    cal_medians: dict[str, float]
    cal_mads: dict[str, float]
    val_thresholds_5pct: dict[str, float]
    n_ppc_draws: int = 48
    probe_models: list[tuple[str, slice, np.ndarray, np.ndarray, np.ndarray]] | None = None
    tension_mean: np.ndarray | None = None
    tension_prec: np.ndarray | None = None
    cal_q95_scales: dict[str, float] | None = None

    @classmethod
    def fit(
        cls,
        x_train: np.ndarray,
        data_train: np.ndarray,
        theta_train: np.ndarray,
        x_val: np.ndarray,
        data_val: np.ndarray,
        post_samples_val: np.ndarray,
        *,
        probe_slices: dict[str, slice] | None = None,
        lw_shrink_x: float = 0.02,
        lw_shrink_data: float = 0.05,
        n_ppc_draws: int = 48,
        flow_layers: int = 4,
        flow_epochs: int = 350,
        seed: int = 303,
    ) -> PreUnblindingOODGuard:
        """Fit and calibrate the OOD guard strictly on in-distribution train + val mocks."""
        x_tr = np.asarray(x_train, dtype=np.float64)
        d_tr = np.asarray(data_train, dtype=np.float64)
        th_tr = np.asarray(theta_train, dtype=np.float64)
        x_va = np.asarray(x_val, dtype=np.float64)
        d_va = np.asarray(data_val, dtype=np.float64)

        # 1. Compressed-space Mahalanobis precision matrix (light correlation shrinkage)
        x_mean = np.mean(x_tr, axis=0)
        x_std = np.maximum(np.std(x_tr, axis=0, ddof=1), 1e-12)
        xz = (x_tr - x_mean[None, :]) / x_std[None, :]
        rx = (xz.T @ xz) / max(x_tr.shape[0] - 1, 1)
        rx = 0.5 * (rx + rx.T)
        rx_s = (1.0 - float(lw_shrink_x)) * rx + float(lw_shrink_x) * np.eye(x_tr.shape[1])
        x_prec = (np.linalg.pinv(rx_s, rcond=1e-10) / x_std[:, None]) / x_std[None, :]
        x_prec = 0.5 * (x_prec + x_prec.T)

        # 2. Marginal normalizing flow p(x)
        mflow = MarginalSplineFlow.train(
            x_tr, x_va, n_layers=int(flow_layers), n_bins=8, bound=6.0,
            hidden_dims=(64, 64), n_epochs=int(flow_epochs), batch_size=128,
            lr=2e-3, weight_decay=1e-3, patience=50, seed=int(seed),
        )

        # 3. Posterior-predictive mean emulator mu(theta_cosmo) and marginal residual covariance C_tot
        ppc_emu = PolynomialMeanEmulator.fit(th_tr, d_tr, degree=2, ridge=1e-3)
        resid = d_tr - ppc_emu.predict(th_tr)
        r_std = np.maximum(np.std(resid, axis=0, ddof=1), 1e-12)
        rz = resid / r_std[None, :]
        rr = (rz.T @ rz) / max(d_tr.shape[0] - 1, 1)
        rr = 0.5 * (rr + rr.T)
        rr_s = (1.0 - float(lw_shrink_data)) * rr + float(lw_shrink_data) * np.eye(d_tr.shape[1])
        cov_tot = (rr_s * r_std[:, None]) * r_std[None, :]
        cov_tot = 0.5 * (cov_tot + cov_tot.T)
        # Ensure strictly SPD Cholesky
        w_e, v_e = np.linalg.eigh(cov_tot)
        w_e = np.maximum(w_e, 1e-12 * float(np.max(w_e)))
        cov_tot_spd = (v_e * w_e[None, :]) @ v_e.T
        cov_tot_spd = 0.5 * (cov_tot_spd + cov_tot_spd.T)
        ppc_chol = np.linalg.cholesky(cov_tot_spd)
        ppc_prec = (np.linalg.pinv(rr_s, rcond=1e-10) / r_std[:, None]) / r_std[None, :]
        ppc_prec = 0.5 * (ppc_prec + ppc_prec.T)

        # 4. Optional zero-shot cross-probe internal consistency (e.g. 2D shear vs 3D vs b2pt)
        probe_models = None
        tension_mean = None
        tension_prec = None
        if probe_slices is not None and len(probe_slices) >= 2:
            p_models = []
            preds_tr = []
            for pname, sl in probe_slices.items():
                xb = d_tr[:, sl]
                mu_b = np.mean(xb, axis=0)
                sd_b = np.maximum(np.std(xb, axis=0, ddof=1), 1e-12)
                xs = np.column_stack([np.ones(xb.shape[0]), (xb - mu_b[None, :]) / sd_b[None, :]])
                reg = 10.0 * np.eye(xs.shape[1], dtype=np.float64)
                reg[0, 0] = 0.0
                wb = np.linalg.solve(xs.T @ xs + reg, xs.T @ th_tr)
                p_models.append((pname, sl, mu_b, sd_b, wb))
                preds_tr.append(xs @ wb)
            # Pairwise differences relative to first probe + adjacent pairs (spans all tensions)
            diffs_tr = [preds_tr[j] - preds_tr[0] for j in range(1, len(preds_tr))]
            if len(preds_tr) >= 3:
                diffs_tr.append(preds_tr[-1] - preds_tr[-2])
            t_mat = np.concatenate(diffs_tr, axis=1)
            t_mu = np.mean(t_mat, axis=0)
            t_cov = np.cov(t_mat, rowvar=False)
            if t_cov.ndim == 0:
                t_cov = np.array([[float(t_cov)]], dtype=np.float64)
            t_cov = 0.5 * (t_cov + t_cov.T) + 1e-8 * np.eye(t_mat.shape[1])
            probe_models = p_models
            tension_mean = t_mu
            tension_prec = np.linalg.pinv(t_cov, rcond=1e-10)

        guard = cls(
            x_mean=x_mean,
            x_prec=x_prec,
            marginal_flow=mflow,
            ppc_mean_emu=ppc_emu,
            ppc_cov_chol=ppc_chol,
            ppc_prec=ppc_prec,
            cal_medians={},
            cal_mads={},
            val_thresholds_5pct={},
            n_ppc_draws=int(n_ppc_draws),
            probe_models=probe_models,
            tension_mean=tension_mean,
            tension_prec=tension_prec,
        )

        # Calibrate standardization and 5% FPR thresholds strictly on held-out validation mocks
        raw_val = guard._raw_component_scores(x_va, d_va, post_samples_val, seed=int(seed) + 17)
        cal_med, cal_mad, cal_q95 = {}, {}, {}
        for k, vals in raw_val.items():
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            q95 = float(np.quantile(vals, 0.95))
            cal_med[k] = med
            cal_mad[k] = max(mad, 1e-6)
            cal_q95[k] = max(q95 - med, max(mad, 1e-6))
        guard.cal_medians = cal_med
        guard.cal_mads = cal_mad
        guard.cal_q95_scales = cal_q95

        scored_val = guard.score(x_va, d_va, post_samples_val, seed=int(seed) + 17)
        guard.val_thresholds_5pct = {
            k: float(np.quantile(v, 0.95)) for k, v in scored_val.items()
        }
        return guard

    def _raw_component_scores(
        self,
        x_obs: np.ndarray,
        data_obs: np.ndarray,
        post_samples: np.ndarray,
        *,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        x_arr = np.atleast_2d(np.asarray(x_obs, dtype=np.float64))
        d_arr = np.atleast_2d(np.asarray(data_obs, dtype=np.float64))
        samps = np.asarray(post_samples, dtype=np.float64)
        if samps.ndim == 2:
            samps = samps[None, :, :]
        n_obs, n_d = d_arr.shape

        # 1. Compressed-space Mahalanobis distance
        dx = x_arr - self.x_mean[None, :]
        maha = np.sqrt(np.maximum(np.sum((dx @ self.x_prec) * dx, axis=1), 0.0))

        # 2. Marginal flow negative log-density
        flow_nll = -self.marginal_flow.log_prob(x_arr)

        # 3. Posterior-predictive reduced chi2 & whitened energy distance
        rng = np.random.default_rng(int(seed))
        m_draw = min(int(self.n_ppc_draws), samps.shape[1])
        ppc_chi2 = np.zeros(n_obs, dtype=np.float64)
        ppc_edist = np.zeros(n_obs, dtype=np.float64)
        # Precompute whitening solve via Cholesky L: y = L^{-1} diff
        for i in range(n_obs):
            idx = rng.choice(samps.shape[1], size=m_draw, replace=False)
            th_s = samps[i, idx]  # (M, d_th)
            mu_s = self.ppc_mean_emu.predict(th_s)  # (M, D)
            diff = d_arr[i][None, :] - mu_s  # (M, D)
            # Whitened residuals w_s = L^{-1} (d_obs - mu(theta_s))
            w_obs = np.linalg.solve(self.ppc_cov_chol, diff.T).T  # (M, D)
            ppc_chi2[i] = float(np.mean(np.sum(w_obs * w_obs, axis=1))) / float(n_d)

            # Posterior-predictive synthetic draws in whitened space: w_pred ~ N(0, I) + L^{-1}(mu_s - mu_mean)
            # Exact whitened distance: ||L^{-1}(d_obs - d_pred)|| = ||w_obs - eps||
            eps = rng.normal(0.0, 1.0, size=(m_draw, n_d))
            d_to_obs = np.linalg.norm(w_obs - eps, axis=1)  # (M,)
            # Pairwise distance among posterior-predictive draws: L^{-1}(mu_s - mu_s') + (eps - eps')
            w_mu = np.linalg.solve(self.ppc_cov_chol, (mu_s - np.mean(mu_s, axis=0, keepdims=True)).T).T
            w_pred = w_mu + eps
            pdist = np.linalg.norm(w_pred[:, None, :] - w_pred[None, :, :], axis=-1)
            mean_pdist = float(np.sum(pdist) / max(m_draw * (m_draw - 1), 1))
            ppc_edist[i] = float(2.0 * np.mean(d_to_obs) - mean_pdist) / math.sqrt(float(n_d))

        out = {
            "mahalanobis": maha,
            "flow_nll": flow_nll,
            "ppc_chi2": ppc_chi2,
            "ppc_energy": ppc_edist,
        }
        if self.probe_models is not None and self.tension_mean is not None and self.tension_prec is not None:
            preds = []
            for _pname, sl, mu_b, sd_b, wb in self.probe_models:
                xs = np.column_stack([np.ones(n_obs), (d_arr[:, sl] - mu_b[None, :]) / sd_b[None, :]])
                preds.append(xs @ wb)
            diffs = [preds[j] - preds[0] for j in range(1, len(preds))]
            if len(preds) >= 3:
                diffs.append(preds[-1] - preds[-2])
            t_obs = np.concatenate(diffs, axis=1)
            dt = t_obs - self.tension_mean[None, :]
            out["probe_tension"] = np.sqrt(np.maximum(np.sum((dt @ self.tension_prec) * dt, axis=1), 0.0))
        return out

    def score(
        self,
        x_obs: np.ndarray,
        data_obs: np.ndarray,
        post_samples: np.ndarray,
        *,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """Compute individual, dedicated `probe_tension`, and combined zero-shot OOD anomaly scores."""
        raw = self._raw_component_scores(x_obs, data_obs, post_samples, seed=seed)
        z_scores = {
            k: (v - self.cal_medians[k]) / self.cal_mads[k]
            for k, v in raw.items()
        }
        ppc_z = 0.5 * (z_scores["ppc_chi2"] + z_scores["ppc_energy"])
        iso_pillars = [z_scores["mahalanobis"], z_scores["flow_nll"], ppc_z]
        pillars = list(iso_pillars)
        if "probe_tension" in z_scores:
            pillars.append(z_scores["probe_tension"])
        combined = sum(pillars) / float(len(pillars))
        combined_max = np.maximum.reduce(pillars)
        out = dict(raw)
        if "probe_tension" in z_scores:
            out["probe_tension_z"] = z_scores["probe_tension"]
            # Tail-calibrated dual-gate score: normalizes each channel by its validation
            # (q95 - median) scale so every channel sits at 1.0 at 5% FPR and no heavy-tailed
            # isotropic channel can drown out flow_nll or probe_tension.
            q_scales = self.cal_q95_scales if self.cal_q95_scales is not None else self.cal_mads
            tail_norm = {
                k: (raw[k] - self.cal_medians[k]) / q_scales[k]
                for k in ("mahalanobis", "flow_nll", "ppc_chi2", "probe_tension")
            }
            out["dual_gate_z"] = np.maximum.reduce(list(tail_norm.values()))
        out["combined_mean_z"] = combined
        out["combined_max_z"] = combined_max
        return out

    def evaluate_alarms(
        self,
        x_obs: np.ndarray,
        data_obs: np.ndarray,
        post_samples: np.ndarray,
        *,
        seed: int = 0,
    ) -> dict[str, object]:
        """Evaluate first-class pre-unblinding OOD alarm channels at validation-calibrated 5% FPR.

        Exposes `probe_tension` as a dedicated first-class alarm channel alongside
        `combined_max_z` and `dual_gate_z` so cross-probe tension anomalies (such as
        unmodeled baryons or blend mismatches) are never diluted by isotropic channels.
        """
        scores = self.score(x_obs, data_obs, post_samples, seed=seed)
        n_obs = scores["combined_max_z"].shape[0]
        alarm_comb = scores["combined_max_z"] > self.val_thresholds_5pct["combined_max_z"]
        has_tension = "probe_tension" in scores and "probe_tension" in self.val_thresholds_5pct
        if has_tension:
            alarm_tens = scores["probe_tension"] > self.val_thresholds_5pct["probe_tension"]
            alarm_dual = scores["dual_gate_z"] > self.val_thresholds_5pct["dual_gate_z"]
        else:
            alarm_tens = np.zeros(n_obs, dtype=bool)
            alarm_dual = alarm_comb.copy()
        per_channel = {
            k: (v > self.val_thresholds_5pct[k])
            for k, v in scores.items()
            if k in self.val_thresholds_5pct
        }
        return {
            "scores": scores,
            "alarm_combined_max": alarm_comb,
            "alarm_probe_tension": alarm_tens,
            "alarm_dual_5pct": alarm_dual,
            "alarm_any_primary": alarm_comb | alarm_tens,
            "per_channel_alarms": per_channel,
            "val_thresholds_5pct": dict(self.val_thresholds_5pct),
        }


# ---------------------------------------------------------------------------
# 8. Euclid-DR1-Calibrated Unrecognized-Blend Prior & MegaCam Chromatic PSF
# ---------------------------------------------------------------------------

# Exact overlap matrix mapping 4 equal-number tomographic bins (S1..S4) onto
# 3 equal-number tomographic bins (B0=[0,1/3], B1=[1/3,2/3], B2=[2/3,1]).
_S1_S4_TO_3BIN_WEIGHTS = np.array(
    [
        [0.75, 0.25, 0.00, 0.00],
        [0.00, 0.50, 0.50, 0.00],
        [0.00, 0.00, 0.25, 0.75],
    ],
    dtype=np.float64,
)


def map_s1_s4_to_3bins(s1_s4: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Map a 4-bin (`S1..S4`) vector onto 3 equal-number source bins by exact quantile overlap."""
    arr = np.asarray(s1_s4, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"Expected 4-element S1..S4 sequence, got shape {arr.shape}")
    mapped = _S1_S4_TO_3BIN_WEIGHTS @ arr
    return (float(mapped[0]), float(mapped[1]), float(mapped[2]))


# River 1 Wave 9 (27k-pair real-sky noise-replaced uberseg Balrog, strictly Euclid DR1-only, zero Q1)
_R1_W9_BALROG_PRESETS: dict[str, dict[str, object]] = {
    "gs_0.4_smooth": {
        "dr1_s1_s4_m": (-0.04019599485967296, -0.02833936743993959, -0.025057296521031946, -0.059486531598927805),
        "dr1_s1_s4_m_err": (0.0069797107595332124, 0.004818830160260698, 0.005326815116453871, 0.005695148968229771),
        "alpha_std": 0.16300148510421103,
        "fom_per_pair_s1_s4": (25.923844207743223, 26.078244553985822, 25.021620568689404, 26.965890301949035),
    },
    "mcal_0.707": {
        "dr1_s1_s4_m": (-0.08009001023769002, -0.030879965876393967, -0.008433013582817006, -0.08689388051297287),
        "dr1_s1_s4_m_err": (0.019081446057511057, 0.015186144178280785, 0.01363649447746757, 0.015074716457783084),
        "alpha_std": 0.6301377476021961,
        "fom_per_pair_s1_s4": (25.92704418556983, 25.96010360902684, 22.76770371792723, 23.492626190626368),
    },
}

_ESTIMATOR_ALIASES: dict[str, str] = {
    "genshear": "gs_0.4_smooth",
    "gs_0.4_smooth": "gs_0.4_smooth",
    "metacal": "mcal_0.707",
    "mcal_0.707": "mcal_0.707",
    "burst10_dr1_rsel": "burst10_dr1_rsel",
}


@dataclass(frozen=True)
class EuclidDR1BlendPrior:
    """Euclid-DR1-calibrated unrecognized-blend multiplicative shear bias prior.

    Default (`estimator="burst10_dr1_rsel"`) is anchored strictly to the Euclid DR1
    Wide North MER/VIS (183.9 deg^2, 1.03M UNIONS S1-S4 galaxies, zero Q1) co-shear +
    selection-response (`R_tot = R_shear + R_sel`) calibration (`S1..S4`: `-1.235%,
    -1.348%, -2.634%, -3.954%`, Delta Burst 9-10).

    Explicit real-sky Balrog estimator modes (`estimator="genshear"` / `"gs_0.4_smooth"`
    and `estimator="metacal"` / `"mcal_0.707"`) ingest River 1 Wave 9's 27,000-pair
    real-sky noise-replaced uberseg Balrog calibration (strictly Euclid DR1-only, zero
    Q1), carrying per-bin multiplicative bias, calibration uncertainty, and relative
    shape-noise scaling (`noise_scale_bins = sqrt(FoM_ref / FoM_est)`).
    """

    dm_fid_bins: tuple[float, ...] = (-0.0128, -0.0220, -0.0362)
    alpha_mean: float = 1.0
    alpha_std: float = 0.25
    alpha_min: float = 0.25
    alpha_max: float = 1.75
    dr1_s1_s4_ref: tuple[float, float, float, float] = (-0.01235, -0.01348, -0.02634, -0.03954)
    estimator: str = "burst10_dr1_rsel"
    dm_err_bins: tuple[float, ...] = (0.0032, 0.0055, 0.0090)
    fom_per_pair_s1_s4: tuple[float, float, float, float] | None = None
    noise_scale_bins: tuple[float, ...] = (1.0, 1.0, 1.0)

    @classmethod
    def from_estimator(
        cls,
        estimator: str = "genshear",
        *,
        ref_estimator: str = "mcal_0.707",
    ) -> EuclidDR1BlendPrior:
        """Construct a strictly Euclid-DR1-anchored blend prior for `genshear` or `metacal`."""
        key = _ESTIMATOR_ALIASES.get(estimator, estimator)
        if key == "burst10_dr1_rsel":
            return cls()
        if key not in _R1_W9_BALROG_PRESETS:
            raise ValueError(f"Unknown estimator '{estimator}'. Choose from {sorted(_ESTIMATOR_ALIASES)}")
        ref_key = _ESTIMATOR_ALIASES.get(ref_estimator, ref_estimator)
        if ref_key not in _R1_W9_BALROG_PRESETS:
            raise ValueError(f"Unknown ref_estimator '{ref_estimator}'.")
        p = _R1_W9_BALROG_PRESETS[key]
        p_ref = _R1_W9_BALROG_PRESETS[ref_key]
        s1_s4 = tuple(float(v) for v in p["dr1_s1_s4_m"])  # type: ignore[union-attr]
        s1_s4_err = np.asarray(p["dr1_s1_s4_m_err"], dtype=np.float64)
        dm_bins = map_s1_s4_to_3bins(s1_s4)
        # Propagate independent S1..S4 error bars quadratically through overlap weights
        err_3 = tuple(float(v) for v in np.sqrt((_S1_S4_TO_3BIN_WEIGHTS**2) @ (s1_s4_err**2)))
        fom_est = np.asarray(p["fom_per_pair_s1_s4"], dtype=np.float64)
        fom_ref = np.asarray(p_ref["fom_per_pair_s1_s4"], dtype=np.float64)
        ns_s1_s4 = np.sqrt(fom_ref / np.maximum(fom_est, 1e-12))
        ns_3 = map_s1_s4_to_3bins(ns_s1_s4)
        a_std = float(p["alpha_std"])  # type: ignore[arg-type]
        a_min = 0.0 if a_std > 0.35 else 0.25
        a_max = 2.5 if a_std > 0.35 else 1.75
        return cls(
            dm_fid_bins=dm_bins,
            alpha_mean=1.0,
            alpha_std=a_std,
            alpha_min=a_min,
            alpha_max=a_max,
            dr1_s1_s4_ref=s1_s4,  # type: ignore[arg-type]
            estimator=key,
            dm_err_bins=err_3,
            fom_per_pair_s1_s4=tuple(float(v) for v in fom_est),  # type: ignore[arg-type]
            noise_scale_bins=ns_3,
        )

    @classmethod
    def from_balrog_summary(
        cls,
        json_path: str | Path,
        *,
        estimator: str = "genshear",
        ref_estimator: str = "mcal_0.707",
    ) -> EuclidDR1BlendPrior:
        """Ingest River 1 Wave 9's exported Euclid-DR1-only real-sky Balrog JSON summary."""
        data = json.loads(Path(json_path).read_text())
        if not bool(data.get("euclid_dr1_only", False)):
            raise ValueError("Balrog summary JSON must satisfy euclid_dr1_only=True (zero Q1).")
        table = data["dr1_blend_prior_transfer_table"]
        if not bool(table.get("euclid_dr1_only", False)):
            raise ValueError("dr1_blend_prior_transfer_table must satisfy euclid_dr1_only=True.")
        ests = table["estimators"]
        key = _ESTIMATOR_ALIASES.get(estimator, estimator)
        ref_key = _ESTIMATOR_ALIASES.get(ref_estimator, ref_estimator)
        if key not in ests:
            raise ValueError(f"Estimator '{key}' not found in {json_path} (available: {sorted(ests)})")
        if ref_key not in ests:
            raise ValueError(f"Reference estimator '{ref_key}' not found in {json_path}")
        e_rec = ests[key]
        r_rec = ests[ref_key]
        s1_s4 = tuple(float(v) for v in e_rec["dr1_s1_s4_m"])
        s1_s4_err = np.asarray(e_rec["dr1_s1_s4_m_err"], dtype=np.float64)
        dm_bins = map_s1_s4_to_3bins(s1_s4)
        err_3 = tuple(float(v) for v in np.sqrt((_S1_S4_TO_3BIN_WEIGHTS**2) @ (s1_s4_err**2)))
        fom_est = np.asarray(e_rec["dr1_s1_s4_fom_per_pair"], dtype=np.float64)
        fom_ref = np.asarray(r_rec["dr1_s1_s4_fom_per_pair"], dtype=np.float64)
        ns_3 = map_s1_s4_to_3bins(np.sqrt(fom_ref / np.maximum(fom_est, 1e-12)))
        kw = e_rec["euclid_dr1_blend_prior_kwargs"]
        a_mean = float(kw.get("alpha_mean", 1.0))
        a_std = float(kw.get("alpha_std", 0.25))
        a_min = 0.0 if a_std > 0.35 else 0.25
        a_max = 2.5 if a_std > 0.35 else 1.75
        return cls(
            dm_fid_bins=dm_bins,
            alpha_mean=a_mean,
            alpha_std=a_std,
            alpha_min=a_min,
            alpha_max=a_max,
            dr1_s1_s4_ref=s1_s4,  # type: ignore[arg-type]
            estimator=key,
            dm_err_bins=err_3,
            fom_per_pair_s1_s4=tuple(float(v) for v in fom_est),  # type: ignore[arg-type]
            noise_scale_bins=ns_3,
        )

    def sample_alpha(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw `size` blend-calibration amplitude realizations clipped to physical bounds."""
        return np.clip(
            rng.normal(self.alpha_mean, self.alpha_std, size=int(size)),
            self.alpha_min,
            self.alpha_max,
        )

    def dm_per_bin(self, alpha_blend: float) -> np.ndarray:
        """Return `(n_src_bins,)` multiplicative shear bias vector `alpha_blend * dm_fid_bins`."""
        return float(alpha_blend) * np.asarray(self.dm_fid_bins, dtype=np.float64)

    def apply_to_shear(
        self,
        g1: np.ndarray,
        g2: np.ndarray,
        alpha_blend: float,
        *,
        dm_override: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply per-bin unrecognized-blend multiplicative response `(1 + dm_b)` to `(n_bins, ...)` shear."""
        dm = (
            np.asarray(dm_override, dtype=np.float64)
            if dm_override is not None
            else self.dm_per_bin(alpha_blend)
        )
        g1_a = np.asarray(g1, dtype=np.float64)
        g2_a = np.asarray(g2, dtype=np.float64)
        if dm.shape[0] != g1_a.shape[0]:
            raise ValueError(f"Expected {g1_a.shape[0]} source bins in dm, got {dm.shape[0]}")
        scale = (1.0 + dm).reshape((dm.shape[0],) + (1,) * (g1_a.ndim - 1))
        return g1_a * scale, g2_a * scale


# Delta Burst 12 & Burst 14 empirical MegaCam chromatic PSF residual (alpha_eff = -0.4293,
# 7.64M/9.18M clean UNIONS PSFEx stars, 97.7% Euclid DR1 purity, zero Q1, dz=0.02 closure).
_MEGACAM_CHROMATIC_S1_S4_MODES: dict[str, tuple[float, float, float, float]] = {
    "none": (0.0, 0.0, 0.0, 0.0),
    "uncorrected": (-3.58e-3, -0.95e-3, +3.15e-3, -0.47e-3),
    "uncorrected_high_b": (-2.92e-3, -0.57e-3, +5.06e-3, +0.94e-3),
    "naive_1color": (-2.60e-3, -3.39e-3, +3.23e-3, +2.76e-3),
    "tomo_2color": (+0.05e-3, -0.28e-3, -0.71e-3, -0.45e-3),
    "tomo_2color_high_b": (-0.07e-3, -0.38e-3, -0.34e-3, +0.38e-3),
}


@dataclass(frozen=True)
class MegaCamChromaticPSFResidual:
    """Empirical MegaCam `alpha_eff = -0.4293` chromatic PSF multiplicative shear residual.

    Anchored to Delta Burst 12 (7.64M clean UNIONS MegaCam PSFEx stars, 97.7% Euclid DR1
    purity, zero Q1) and Delta Burst 14 (40-CCD focal-plane closure confirming uniform
    tomographic 2-color correction stays `< 0.15%` on every CCD).
    """

    mode: str = "tomo_2color"
    dm_s1_s4: tuple[float, float, float, float] = (+0.05e-3, -0.28e-3, -0.71e-3, -0.45e-3)
    alpha_eff: float = -0.4293

    @classmethod
    def from_mode(cls, mode: str) -> MegaCamChromaticPSFResidual:
        if mode not in _MEGACAM_CHROMATIC_S1_S4_MODES:
            raise ValueError(
                f"Unknown chromatic PSF mode '{mode}'. Choose from {sorted(_MEGACAM_CHROMATIC_S1_S4_MODES)}"
            )
        return cls(mode=mode, dm_s1_s4=_MEGACAM_CHROMATIC_S1_S4_MODES[mode], alpha_eff=-0.4293)

    def dm_per_bin(self, n_src_bins: int = 3) -> np.ndarray:
        """Return per-bin multiplicative chromatic shear bias `(n_src_bins,)`."""
        if int(n_src_bins) == 4:
            return np.asarray(self.dm_s1_s4, dtype=np.float64)
        if int(n_src_bins) == 3:
            return np.asarray(map_s1_s4_to_3bins(self.dm_s1_s4), dtype=np.float64)
        raise ValueError(f"Unsupported n_src_bins={n_src_bins}; expected 3 or 4.")

    def apply_to_shear(
        self,
        g1: np.ndarray,
        g2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply empirical MegaCam chromatic PSF multiplicative shear residual `(1 + dm_chrom_b)`."""
        g1_a = np.asarray(g1, dtype=np.float64)
        g2_a = np.asarray(g2, dtype=np.float64)
        dm = self.dm_per_bin(n_src_bins=g1_a.shape[0])
        scale = (1.0 + dm).reshape((dm.shape[0],) + (1,) * (g1_a.ndim - 1))
        return g1_a * scale, g2_a * scale


def flow_conditional_slice_posterior(
    flow: ConditionalSplineFlowEnsemble,
    x_obs: np.ndarray,
    *,
    fixed_indices: Sequence[int],
    fixed_values: Sequence[float],
    n_samples: int = 1000,
    n_proposal: int = 2500,
    temperature: float | Sequence[float] = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact importance-sampled conditional slice `q(theta_free | x, theta_fixed = val)` of a trained Flow.

    Draws an adaptive Gaussian proposal around the unconditional Flow posterior of `theta_free`
    (inflated by 2.2x covariance for heavy tail coverage), evaluates exact `flow.log_prob` at
    `(theta_free, theta_fixed)`, and returns `(resampled_free_draws, ess_per_obs)`.
    """
    x_arr = np.atleast_2d(np.asarray(x_obs, dtype=np.float64))
    n_obs = x_arr.shape[0]
    d_th = int(flow.d_theta)
    fix_idx = [int(i) for i in fixed_indices]
    fix_val = np.asarray(fixed_values, dtype=np.float64)
    free_idx = [i for i in range(d_th) if i not in fix_idx]
    d_free = len(free_idx)
    if d_free == 0:
        raise ValueError("At least one parameter must remain free.")

    lo_free = np.array([flow.prior_bounds[i][0] for i in free_idx], dtype=np.float64)
    hi_free = np.array([flow.prior_bounds[i][1] for i in free_idx], dtype=np.float64)
    span_free = hi_free - lo_free

    # Draw unconditional posterior samples to center the adaptive Gaussian proposal
    base_samps = flow.sample(x_arr, n_samples=400, seed=int(seed), temperature=temperature)
    rng = np.random.default_rng(int(seed) + 7919)

    out_samps = np.zeros((n_obs, int(n_samples), d_free), dtype=np.float64)
    ess_arr = np.zeros(n_obs, dtype=np.float64)

    for i in range(n_obs):
        b_free = base_samps[i][:, free_idx]
        mu = np.mean(b_free, axis=0)
        cov = np.cov(b_free, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        # Inflate proposal covariance for safe tail coverage
        cov_prop = 2.2 * (0.5 * (cov + cov.T)) + np.diag((0.05 * span_free) ** 2)
        chol = np.linalg.cholesky(cov_prop)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))

        # Sample proposal inside prior box
        cand_list = []
        need = int(n_proposal)
        for _ in range(12):
            if need <= 0:
                break
            n_try = max(int(need * 1.8), 256)
            z = rng.normal(0.0, 1.0, size=(n_try, d_free))
            p_try = mu[None, :] + z @ chol.T
            in_box = np.all((p_try > lo_free[None, :] + 1e-6 * span_free[None, :]) & (p_try < hi_free[None, :] - 1e-6 * span_free[None, :]), axis=1)
            p_in = p_try[in_box]
            if p_in.shape[0] > 0:
                take = min(p_in.shape[0], need)
                cand_list.append(p_in[:take])
                need -= take
        if need > 0:
            u_fill = lo_free[None, :] + rng.uniform(0.01, 0.99, size=(need, d_free)) * span_free[None, :]
            cand_list.append(u_fill)
        prop_free = np.concatenate(cand_list, axis=0)  # (n_prop, d_free)

        # Evaluate log proposal density (Gaussian)
        diff = prop_free - mu[None, :]
        y = np.linalg.solve(chol, diff.T)
        log_q_prop = -0.5 * (d_free * math.log(2.0 * math.pi) + logdet + np.sum(y * y, axis=0))

        # Assemble full theta with fixed parameters inserted
        th_full = np.zeros((prop_free.shape[0], d_th), dtype=np.float64)
        th_full[:, free_idx] = prop_free
        for k_idx, k_val in zip(fix_idx, fix_val):
            th_full[:, k_idx] = k_val

        x_rep = np.repeat(x_arr[i : i + 1], prop_free.shape[0], axis=0)
        log_p_target = flow.log_prob(x_rep, th_full, temperature=temperature)

        log_w = log_p_target - log_q_prop
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            w = np.full(prop_free.shape[0], 1.0 / prop_free.shape[0], dtype=np.float64)
        else:
            w /= w_sum
        ess_arr[i] = 1.0 / max(float(np.sum(w * w)), 1e-30)

        idx_res = rng.choice(prop_free.shape[0], size=int(n_samples), replace=True, p=w)
        out_samps[i] = prop_free[idx_res]

    return out_samps, ess_arr
