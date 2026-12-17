"""Atmospheric coherence and Gaussian-process PSF interpolation (`gp8`).

Implements the S/N-weighted Gaussian-process PSF moment model over focal-plane
coordinates `(u, v)` [arcmin] with:
- von Kármán / Kolmogorov Matérn $\\nu = 5/6$ spatial correlation kernel,
- per-CCD constant and linear gradient terms,
- low-rank focal-plane optical eigenmodes (`wmodes`),
- optional multi-exposure temporal coherence (`tau_seconds`, `NB4` kernel),
- S/N-dependent heteroscedastic star noise (`sn0 + sk / snr^2`),
- magnitude-dependent size curve correction (`mag_curve`).

Not differentiable (SciPy Cholesky and L-BFGS-B optimization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import gamma, kv

__all__ = [
    "Gp8Hyperparams",
    "Gp8Model",
    "fit_gp8_hyperparams",
    "gp8_kernel",
    "matern_5_6",
    "predict_gp8",
]

_NU = 5.0 / 6.0
_LOG_R_GRID = np.linspace(np.log(1e-5), np.log(60.0), 4000)
_MATERN_GRID = (
    (2.0 ** (1.0 - _NU) / gamma(_NU)) * np.exp(_LOG_R_GRID) ** _NU * kv(_NU, np.exp(_LOG_R_GRID))
)


def matern_5_6(r: np.ndarray | float) -> np.ndarray:
    """Evaluate the unit-variance Matérn $\\nu = 5/6$ correlation function at scaled radius `r`."""
    r_arr = np.asarray(r, dtype=np.float64)
    out = np.interp(np.log(np.maximum(r_arr, 1e-5)), _LOG_R_GRID, _MATERN_GRID, right=0.0)
    return np.where(r_arr <= 1e-5, 1.0, out)


@dataclass(frozen=True)
class Gp8Hyperparams:
    """Positive hyperparameters for a single-exposure `gp8` (`W8`) GP kernel.

    Attributes
    ----------
    s_spatial : float
        Variance of the Matérn-5/6 atmospheric/focal-plane field.
    l_spatial : float
        Correlation length [arcmin] of the Matérn-5/6 field.
    s_ccd : float
        Per-CCD constant offset variance.
    s_grad : float
        Per-CCD linear gradient variance [arcmin^-2].
    s_mode : float
        Scale factor multiplying the low-rank optical eigenmode covariance.
    s_noise0 : float
        Noise floor variance (independent of S/N).
    s_noise_snr : float
        S/N-scaled noise variance multiplying normalized `1 / snr^2`.
    """

    s_spatial: float = 1e-4
    l_spatial: float = 10.0
    s_ccd: float = 1e-5
    s_grad: float = 1e-6
    s_mode: float = 1.0
    s_noise0: float = 1e-5
    s_noise_snr: float = 1e-4

    def to_log_vector(self) -> np.ndarray:
        return np.log(
            np.array(
                [
                    self.s_spatial,
                    self.l_spatial,
                    self.s_ccd,
                    self.s_grad,
                    self.s_mode,
                    self.s_noise0,
                    self.s_noise_snr,
                ],
                dtype=np.float64,
            )
        )

    @classmethod
    def from_log_vector(cls, log_theta: np.ndarray) -> Gp8Hyperparams:
        vals = np.exp(np.asarray(log_theta, dtype=np.float64))
        return cls(*[float(v) for v in vals])


def _mode_loadings(
    fine_cell: np.ndarray,
    mode_vectors: np.ndarray | None,
    *,
    field: Literal["e", "t"],
    n_fine: int,
) -> np.ndarray | None:
    if mode_vectors is None or mode_vectors.size == 0:
        return None
    fc = np.asarray(fine_cell, dtype=np.int64)
    if field == "e":
        return np.concatenate([mode_vectors[fc], mode_vectors[n_fine + fc]], axis=0)
    return mode_vectors[fc]


def gp8_kernel(
    uv_a: np.ndarray,
    ccd_a: np.ndarray,
    uv_b: np.ndarray,
    ccd_b: np.ndarray,
    params: Gp8Hyperparams,
    *,
    ccd_centers: np.ndarray,
    field: Literal["e", "t"] = "e",
    fine_a: np.ndarray | None = None,
    fine_b: np.ndarray | None = None,
    mode_vectors: np.ndarray | None = None,
    mode_eigenvalues: np.ndarray | None = None,
    n_fine: int = 1280,
    time_a: np.ndarray | None = None,
    time_b: np.ndarray | None = None,
    tau_seconds: float | None = None,
) -> np.ndarray:
    """Compute the `gp8` covariance matrix between focal-plane point sets `a` and `b`.

    For `field="e"`, returns the `(2*Na, 2*Nb)` block covariance for stacked `(e1, e2)`;
    for `field="t"`, returns `(Na, Nb)` for fractional size residual `dT / T`.
    """
    ua = np.asarray(uv_a, dtype=np.float64)
    ub = np.asarray(uv_b, dtype=np.float64)
    ca = np.asarray(ccd_a, dtype=np.int64)
    cb = np.asarray(ccd_b, dtype=np.int64)

    dist = np.sqrt(np.sum((ua[:, None, :] - ub[None, :, :]) ** 2, axis=-1))
    same_ccd = (ca[:, None] == cb[None, :]).astype(np.float64)
    du_a = ua - ccd_centers[ca]
    du_b = ub - ccd_centers[cb]
    grad_dot = same_ccd * (du_a @ du_b.T)

    k_base = (
        params.s_spatial * matern_5_6(dist / params.l_spatial)
        + params.s_ccd * same_ccd
        + params.s_grad * grad_dot
    )
    if time_a is not None and time_b is not None and tau_seconds is not None:
        dt_decay = np.exp(
            -np.abs(
                np.asarray(time_a, dtype=np.float64)[:, None]
                - np.asarray(time_b, dtype=np.float64)[None, :]
            )
            / float(tau_seconds)
        )
        k_base = k_base * dt_decay

    n_comp = 2 if field == "e" else 1
    k_full = np.kron(np.eye(n_comp, dtype=np.float64), k_base)

    if (
        mode_vectors is not None
        and mode_eigenvalues is not None
        and fine_a is not None
        and fine_b is not None
    ):
        phi_a = _mode_loadings(fine_a, mode_vectors, field=field, n_fine=n_fine)
        phi_b = _mode_loadings(fine_b, mode_vectors, field=field, n_fine=n_fine)
        if phi_a is not None and phi_b is not None:
            k_full = k_full + params.s_mode * (
                (phi_a * np.asarray(mode_eigenvalues, dtype=np.float64)) @ phi_b.T
            )
    return k_full


def fit_gp8_hyperparams(
    uv: np.ndarray,
    ccd: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    *,
    ccd_centers: np.ndarray,
    field: Literal["e", "t"] = "e",
    fine_cell: np.ndarray | None = None,
    mode_vectors: np.ndarray | None = None,
    mode_eigenvalues: np.ndarray | None = None,
    n_fine: int = 1280,
    init: Gp8Hyperparams | None = None,
    maxiter: int = 80,
    min_length: float = float(np.exp(-2.0)),
) -> Gp8Hyperparams:
    """Fit `gp8` hyperparameters by maximizing the Gaussian-process log marginal likelihood.

    `min_length` [arcmin] floors the Matérn correlation length; set it near the star spacing so
    star-to-star noise cannot pass for a field shorter than the stars can resolve."""
    y_arr = np.asarray(y, dtype=np.float64)
    if field == "e" and y_arr.ndim != 2:
        raise ValueError("y must have shape (N, 2) for field='e'.")
    if field == "t":
        y_arr = y_arr.reshape(-1, 1)
    y_flat = y_arr.T.ravel()
    n_comp = y_arr.shape[1]

    q_raw = 1.0 / np.maximum(np.asarray(snr, dtype=np.float64), 1.0) ** 2
    q_norm = q_raw / max(float(np.median(q_raw)), 1e-30)

    x0 = (Gp8Hyperparams() if init is None else init).to_log_vector()
    x0[1] = max(x0[1], float(np.log(min_length)))
    bounds = [(-20.0, 2.0), (float(np.log(min_length)), 6.0), (-20.0, 2.0), (-20.0, 2.0), (-15.0, 5.0), (-20.0, 2.0), (-20.0, 2.0)]

    def _neg_log_marginal(log_th: np.ndarray) -> float:
        p = Gp8Hyperparams.from_log_vector(log_th)
        k_mat = gp8_kernel(
            uv,
            ccd,
            uv,
            ccd,
            p,
            ccd_centers=ccd_centers,
            field=field,
            fine_a=fine_cell,
            fine_b=fine_cell,
            mode_vectors=mode_vectors,
            mode_eigenvalues=mode_eigenvalues,
            n_fine=n_fine,
        )
        diag_noise = np.tile(p.s_noise0 + p.s_noise_snr * q_norm, n_comp) + 1e-12
        k_mat[np.diag_indices_from(k_mat)] += diag_noise
        try:
            cf = cho_factor(k_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e30
        alpha = cho_solve(cf, y_flat, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        return 0.5 * (float(y_flat @ alpha) + logdet)

    res = minimize(_neg_log_marginal, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
    return Gp8Hyperparams.from_log_vector(res.x)


@dataclass(frozen=True)
class Gp8Model:
    """Trained single-exposure `gp8` PSF moment interpolator in focal-plane coordinates."""

    uv_train: np.ndarray
    ccd_train: np.ndarray
    fine_train: np.ndarray | None
    q_train: np.ndarray
    residuals_train: np.ndarray
    mean_offset: np.ndarray
    t_median: float
    ccd_centers: np.ndarray
    params_e: Gp8Hyperparams
    params_t: Gp8Hyperparams
    static_map: np.ndarray | None = None
    mode_vectors_e: np.ndarray | None = None
    mode_eigenvalues_e: np.ndarray | None = None
    mode_vectors_t: np.ndarray | None = None
    mode_eigenvalues_t: np.ndarray | None = None
    n_fine: int = 1280
    mag_grid: np.ndarray | None = None
    mag_size_curve: np.ndarray | None = None


def predict_gp8(
    model: Gp8Model,
    uv_query: np.ndarray,
    ccd_query: np.ndarray,
    *,
    fine_query: np.ndarray | None = None,
    mag_query: np.ndarray | None = None,
) -> np.ndarray:
    """Predict focal-plane PSF moments `(e1, e2, T)` at query locations using `Gp8Model`.

    Returns an array of shape `(N_query, 3)` containing `(e1, e2, T)` where `T` has the
    exposure median size restored and optional magnitude-dependent size curve added.
    """
    uq = np.asarray(uv_query, dtype=np.float64)
    cq = np.asarray(ccd_query, dtype=np.int64)
    n_q = uq.shape[0]
    pred = np.zeros((n_q, 3), dtype=np.float64)

    for field, cols, params, mvec, mval in (
        ("e", [0, 1], model.params_e, model.mode_vectors_e, model.mode_eigenvalues_e),
        ("t", [2], model.params_t, model.mode_vectors_t, model.mode_eigenvalues_t),
    ):
        n_comp = len(cols)
        y_flat = model.residuals_train[:, cols].T.ravel()
        k_tt = gp8_kernel(
            model.uv_train,
            model.ccd_train,
            model.uv_train,
            model.ccd_train,
            params,
            ccd_centers=model.ccd_centers,
            field=field,
            fine_a=model.fine_train,
            fine_b=model.fine_train,
            mode_vectors=mvec,
            mode_eigenvalues=mval,
            n_fine=model.n_fine,
        )
        diag_noise = np.tile(params.s_noise0 + params.s_noise_snr * model.q_train, n_comp) + 1e-12
        k_tt[np.diag_indices_from(k_tt)] += diag_noise
        cf = cho_factor(k_tt, lower=True, check_finite=False)
        k_qt = gp8_kernel(
            uq,
            cq,
            model.uv_train,
            model.ccd_train,
            params,
            ccd_centers=model.ccd_centers,
            field=field,
            fine_a=fine_query,
            fine_b=model.fine_train,
            mode_vectors=mvec,
            mode_eigenvalues=mval,
            n_fine=model.n_fine,
        )
        pred[:, cols] = (k_qt @ cho_solve(cf, y_flat, check_finite=False)).reshape(n_comp, n_q).T

    total = model.mean_offset[None, :] + pred
    if model.static_map is not None and fine_query is not None:
        total = total + model.static_map[np.asarray(fine_query, dtype=np.int64)]

    t_out = (total[:, 2] + 1.0) * model.t_median
    if (
        mag_query is not None
        and model.mag_grid is not None
        and model.mag_size_curve is not None
    ):
        t_out = t_out + model.t_median * np.interp(
            np.asarray(mag_query, dtype=np.float64), model.mag_grid, model.mag_size_curve
        )
    return np.column_stack([total[:, 0], total[:, 1], t_out])
