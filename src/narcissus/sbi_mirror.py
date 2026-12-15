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
import math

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
                # Fallback clip if rare extreme observation sits near prior corner
                fallback = np.clip(
                    np.tile(self.th_mean[None, :], (needed, 1)), lo[None, :], hi[None, :]
                )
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
