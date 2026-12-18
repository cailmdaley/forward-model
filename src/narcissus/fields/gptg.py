"""Generalized point-transformed Gaussian (GPTG) fields on the sphere.

Alternative to the shifted lognormal transform in `lognormal`: maps a correlated
unit-variance Gaussian field `x ~ N(0, 1)` through a smooth two-tailed point transform
(Zhong et al. 2025, arXiv:2411.04759, Table 1) whose underdense and overdense slopes are
independent, while reproducing the exact target auto- and cross-shell angular power
spectra `shell_cls[i, j, ell]`.

Supported forms (both normalised to zero mean and unit variance by Gauss-Hermite
quadrature, then scaled by `sqrt(cl2var(C_ell^{ii}))`):

- 4-parameter DoubleLog (`params = (a1, a2, x0, t)`):
      h(x) = exp(a1 x - a1^2 / 2) (1 + exp((x - x0) t))^((a2 - a1) / t)
- 5-parameter GPTG (`params = (a1, a2, x0, t, b)`):
      h(x) = (exp(a1 x - a1^2 / 2) + b x) (1 + exp((x - x0) t))^((a2 - a1) / t)

Setting `a1 = a2 = alpha` and `b = 0` recovers the exact shifted lognormal with
`sigma_g = alpha` and `shift = std / sqrt(expm1(alpha^2))`.

Correlation mapping uses the orthonormal probabilists' Hermite (Mehler) expansion
`xi_Y^{ij}(rho) = sum_{k=1}^K c_{i,k} c_{j,k} rho^k`, solved in harmonic space by the
same Gauss-Newton iteration and implicit differentiation as `lognormal`. Differentiable
with respect to `shell_cls`, `params`, and `latents`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import lognormal, sht

__all__ = [
    "lognormal_params",
    "transform",
    "hermite_coefficients",
    "gaussian_to_gptg_spectrum",
    "solve_gptg_spectrum",
    "solve_gptg_spectra",
    "gaussian_alms_to_gptg_shells",
    "gptg_shells",
    "fit_gptg_params",
]


@lru_cache(maxsize=32)
def _gauss_hermite_normal(n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for `E_{x ~ N(0, 1)}[f(x)]`."""
    x, w = np.polynomial.hermite_e.hermegauss(int(n_quad))
    return x.astype(np.float64), (w / math.sqrt(2.0 * math.pi)).astype(np.float64)


@lru_cache(maxsize=32)
def _orthonormal_hermite(order: int, n_quad: int) -> np.ndarray:
    """Orthonormal probabilists' Hermite polynomials `He_k(x) / sqrt(k!)`, shape `(order + 1, n_quad)`."""
    x, _ = _gauss_hermite_normal(n_quad)
    k_max = int(order)
    h = np.empty((k_max + 1, x.shape[0]), dtype=np.float64)
    h[0] = 1.0
    if k_max >= 1:
        h[1] = x
    for k in range(2, k_max + 1):
        h[k] = (x * h[k - 1] - math.sqrt(k - 1.0) * h[k - 2]) / math.sqrt(float(k))
    return h


def _unpack_params(params: jax.Array):
    params = jnp.asarray(params)
    n_p = params.shape[-1]
    if n_p not in (4, 5):
        raise ValueError(f"params last axis must have length 4 or 5, got {n_p}")
    a1 = params[..., 0]
    a2 = params[..., 1]
    x0 = params[..., 2]
    t = params[..., 3]
    b = params[..., 4] if n_p == 5 else jnp.zeros_like(a1)
    return a1, a2, x0, t, b


def _raw_transform(x: jax.Array, a1, a2, x0, t, b) -> jax.Array:
    """Unnormalised `h(x)` (DoubleLog when `b = 0`, 5-parameter GPTG when `b != 0`)."""
    t_safe = jnp.where(jnp.abs(t) > 1e-8, t, jnp.ones_like(t) * 1e-8)
    slope_log = ((a2 - a1) / t_safe) * jax.nn.softplus((x - x0) * t_safe)
    exp_part = jnp.exp(a1 * x - 0.5 * a1 * a1 + slope_log)
    return exp_part + b * x * jnp.exp(slope_log)


def _moments(params: jax.Array, n_quad: int) -> tuple[jax.Array, jax.Array]:
    """Mean and standard deviation of `_raw_transform(X)` for `X ~ N(0, 1)`."""
    dtype = params.dtype
    xq_np, wq_np = _gauss_hermite_normal(n_quad)
    xq = jnp.asarray(xq_np, dtype=dtype)
    wq = jnp.asarray(wq_np, dtype=dtype)
    a1, a2, x0, t, b = [v[..., None] for v in _unpack_params(params)]
    hq = _raw_transform(xq, a1, a2, x0, t, b)
    mean = jnp.sum(wq * hq, axis=-1)
    var = jnp.sum(wq * (hq - mean[..., None]) ** 2, axis=-1)
    std = jnp.sqrt(jnp.maximum(var, jnp.asarray(1e-30, dtype=dtype)))
    return mean, std


def lognormal_params(shift: float, std: float) -> np.ndarray:
    """4-parameter GPTG vector `(alpha, alpha, 0, 1)` matching a shifted lognormal `(shift, std)`."""
    alpha = math.sqrt(math.log1p((float(std) / float(shift)) ** 2))
    return np.array([alpha, alpha, 0.0, 1.0], dtype=np.float64)


def transform(
    x: jax.Array,
    params: jax.Array,
    *,
    scale: float | jax.Array = 1.0,
    n_quad: int = 96,
) -> jax.Array:
    """Apply the zero-mean, `scale`-std GPTG point transform to a unit-variance Gaussian field `x`.

    Parameters
    ----------
    x
        Standard-normal Gaussian field `x ~ N(0, 1)`, any shape `(*batch, ...)`.
    params
        Transform parameters `(a1, a2, x0, t)` or `(a1, a2, x0, t, b)`, broadcastable to
        `x` on leading axes (length 4 or 5 on the last axis).
    scale
        Output standard deviation (default `1.0`).
    n_quad
        Gauss-Hermite quadrature nodes used to normalise mean and variance.
    """
    x = jnp.asarray(x)
    params = jnp.asarray(params, dtype=x.dtype)
    mean, std = _moments(params, n_quad)
    extra = x.ndim - (params.ndim - 1)
    if extra > 0:
        expand = (slice(None),) * (params.ndim - 1) + (None,) * extra
        a1, a2, x0, t, b = [v[expand] for v in _unpack_params(params)]
        mean = mean[expand]
        std = std[expand]
        scale_arr = jnp.asarray(scale, dtype=x.dtype)
        if scale_arr.ndim == params.ndim - 1:
            scale_arr = scale_arr[expand]
    else:
        a1, a2, x0, t, b = _unpack_params(params)
        scale_arr = jnp.asarray(scale, dtype=x.dtype)
    hx = _raw_transform(x, a1, a2, x0, t, b)
    return scale_arr * (hx - mean) / std


def hermite_coefficients(
    params: jax.Array,
    *,
    order: int = 32,
    n_quad: int = 96,
) -> jax.Array:
    """Orthonormal Hermite coefficients `c_1 .. c_order` of the unit-variance GPTG transform.

    Satisfies `sum_{k=1}^order c_k^2 = 1` (up to truncation at `order`). For two shells
    with standard deviations `s1, s2` and coefficients `c1, c2`, the correlation map is
    `xi_Y(rho) = s1 s2 sum_{k=1}^order c_{1,k} c_{2,k} rho^k`. Differentiable wrt `params`.

    Parameters
    ----------
    params
        Transform parameters, shape `(..., 4)` or `(..., 5)`.
    order
        Highest Hermite degree `K` (default `32`).
    n_quad
        Gauss-Hermite quadrature nodes (default `96`).

    Returns
    -------
    jax.Array
        Coefficients for degrees `1 .. order`, shape `(..., order)`.
    """
    params = jnp.asarray(params)
    dtype = params.dtype
    xq_np, wq_np = _gauss_hermite_normal(n_quad)
    h_np = _orthonormal_hermite(order, n_quad)[1:]  # (order, n_quad), skip k=0
    xq = jnp.asarray(xq_np, dtype=dtype)
    wq = jnp.asarray(wq_np, dtype=dtype)
    h_mat = jnp.asarray(h_np, dtype=dtype)

    a1, a2, x0, t, b = [v[..., None] for v in _unpack_params(params)]
    hq = _raw_transform(xq, a1, a2, x0, t, b)
    mean = jnp.sum(wq * hq, axis=-1, keepdims=True)
    centered = hq - mean
    std = jnp.sqrt(jnp.maximum(jnp.sum(wq * centered**2, axis=-1, keepdims=True), jnp.asarray(1e-30, dtype=dtype)))
    yhat = centered / std
    return jnp.einsum("...q,kq->...k", yhat * wq, h_mat)


def _mehler_poly(rho: jax.Array, p: jax.Array) -> jax.Array:
    """Evaluate `sum_{k=1}^K p[k - 1] * rho^k` via Horner's method."""
    acc = jnp.zeros_like(rho)
    for k in range(p.shape[0] - 1, -1, -1):
        acc = (acc + p[k]) * rho
    return acc


def _mehler_poly_deriv(rho: jax.Array, p: jax.Array) -> jax.Array:
    """Evaluate `sum_{k=1}^K k * p[k - 1] * rho^(k - 1)` via Horner's method."""
    acc = jnp.zeros_like(rho)
    for k in range(p.shape[0] - 1, -1, -1):
        acc = acc * rho + float(k + 1) * p[k]
    return acc


def gaussian_to_gptg_spectrum(
    gl: jax.Array,
    coeffs1: jax.Array,
    coeffs2: jax.Array | None = None,
    *,
    pad: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """GPTG spectrum realised by a unit-variance Gaussian correlation spectrum `gl`.

    Computes `L^-1(sum_{k=1}^K c_{1,k} c_{2,k} (L gl)^k)` where `coeffs1, coeffs2` are
    the scaled Hermite coefficients `sigma_y * hermite_coefficients(params)`. Differentiable.
    """
    gl = jnp.asarray(gl)
    c1 = jnp.asarray(coeffs1, dtype=gl.dtype)
    c2 = c1 if coeffs2 is None else jnp.asarray(coeffs2, dtype=gl.dtype)
    n = gl.shape[0]
    pad_eff = 2 * n if pad is None else int(pad)
    rho = lognormal.cl2corr(jnp.pad(gl, (0, pad_eff)), nthreads=int(nthreads))
    return lognormal.corr2cl(_mehler_poly(rho, c1 * c2), nthreads=int(nthreads))[:n]


def solve_gptg_spectrum(
    cl: jax.Array,
    coeffs1: jax.Array,
    coeffs2: jax.Array | None = None,
    *,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 40,
    fix_monopole: bool = True,
    nthreads: int = 1,
) -> jax.Array:
    """Solve for the unit-variance Gaussian spectrum reproducing target GPTG spectrum `cl`.

    Uses Gauss-Newton iteration on Gauss-Legendre Legendre transforms with implicit
    differentiation through `cl`, `coeffs1`, and `coeffs2`.

    Parameters
    ----------
    cl
        Target GPTG angular spectrum, shape `(nl,)`.
    coeffs1, coeffs2
        Scaled Hermite coefficients `sigma_y * hermite_coefficients(params)`, shape `(order,)`.
        `coeffs2` defaults to `coeffs1`.
    pad, cltol, maxiter, fix_monopole, nthreads
        Solver settings, as in `lognormal.solve_gaussian_spectrum`.
    """
    cl = jnp.asarray(cl)
    c1 = jnp.asarray(coeffs1, dtype=cl.dtype)
    c2 = c1 if coeffs2 is None else jnp.asarray(coeffs2, dtype=cl.dtype)
    n = cl.shape[0]
    pad_eff = 2 * n if pad is None else int(pad)
    return _solve_gptg_cl_core(
        cl, c1 * c2, pad_eff, float(cltol), int(maxiter), bool(fix_monopole), int(nthreads)
    )


# @sc [decision:lightcone_engine.matter_field_model]
def solve_gptg_spectra(
    shell_cls: jax.Array,
    params: jax.Array,
    *,
    order: int = 32,
    n_quad: int = 96,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 40,
    fix_monopole: bool = True,
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Solve for the symmetric matrix of unit-variance Gaussian spectra for GPTG shells.

    Parameters
    ----------
    shell_cls
        Symmetric target spectra, shape `(S, S, nl)`.
    params
        GPTG parameters, shape `(4,)`, `(5,)`, `(S, 4)`, or `(S, 5)`.
    order, n_quad
        Hermite expansion order and Gauss-Hermite quadrature nodes.
    ncorr, ncorr_full_below_ell, pad, cltol, maxiter, fix_monopole, nthreads
        As in `lognormal.solve_gaussian_spectra`.

    Returns
    -------
    gls
        Symmetric Gaussian spectra with unit point variance on the diagonal, `(S, S, nl)`.
    scales
        Target shell standard deviations `sqrt(cl2var(shell_cls[i, i]))`, shape `(S,)`.
    """
    shell_cls = jnp.asarray(shell_cls)
    n_shells, _, n_ell = shell_cls.shape
    dtype = shell_cls.dtype
    params_arr = jnp.asarray(params, dtype=dtype)
    if params_arr.ndim == 1:
        params_arr = jnp.broadcast_to(params_arr[None, :], (n_shells, params_arr.shape[0]))
    diag_var = lognormal.cl2var(jnp.diagonal(shell_cls, axis1=0, axis2=1).T)
    scales = jnp.sqrt(jnp.maximum(diag_var, jnp.asarray(0.0, dtype=dtype)))
    c_hat = hermite_coefficients(params_arr, order=order, n_quad=n_quad)  # (S, order)
    coeffs = scales[:, None] * c_hat

    pad_eff = 2 * n_ell if pad is None else int(pad)
    l_cut = max(0, min(int(ncorr_full_below_ell), n_ell))
    max_lag = n_shells - 1 if ncorr is None or l_cut >= n_ell else min(int(ncorr), n_shells - 1)
    tasks = [
        (i, j, n_ell if i - j <= max_lag else l_cut)
        for i in range(n_shells)
        for j in range(i + 1)
        if i - j <= max_lag or l_cut > 0
    ]

    def _solve(cl, pk, n, threads):
        return _solve_gptg_cl_core(
            cl, pk, pad_eff if n == n_ell else 2 * n, float(cltol), int(maxiter), bool(fix_monopole), threads
        )

    is_traced = isinstance(shell_cls, jax.core.Tracer) or isinstance(params_arr, jax.core.Tracer)
    if not is_traced:
        cls_np = np.asarray(shell_cls)
        coeffs_np = np.asarray(coeffs)
        tasks = [t for t in tasks if np.any(cls_np[t[0], t[1], : t[2]] != 0.0)]
        nthreads_i = max(1, int(nthreads))

        def _solve_task(t):
            i, j, n = t
            cl = jnp.asarray(cls_np[i, j, :n], dtype=dtype)
            pk = jnp.asarray(coeffs_np[i] * coeffs_np[j], dtype=dtype)
            return t, np.asarray(_solve(cl, pk, n, 1 if nthreads_i > 1 else nthreads_i))

        gls_np = np.zeros_like(cls_np)
        if tasks:
            results = [_solve_task(tasks[0])]
            if nthreads_i > 1 and len(tasks) > 1:
                with ThreadPoolExecutor(max_workers=min(nthreads_i, len(tasks) - 1)) as pool:
                    results += list(pool.map(_solve_task, tasks[1:]))
            else:
                results += [_solve_task(t) for t in tasks[1:]]
            for (i, j, n), gl in results:
                gls_np[i, j, :n] = gl
                gls_np[j, i, :n] = gl
        return jnp.asarray(gls_np), scales

    gls = jnp.zeros_like(shell_cls)
    for n in sorted({t[2] for t in tasks}):
        ii = np.asarray([t[0] for t in tasks if t[2] == n], dtype=np.int32)
        jj = np.asarray([t[1] for t in tasks if t[2] == n], dtype=np.int32)
        gl = jax.lax.map(
            lambda pair: _solve(pair[0], pair[1], n, int(nthreads)),
            (shell_cls[ii, jj, :n], coeffs[ii] * coeffs[jj]),
        )
        gls = gls.at[ii, jj, :n].set(gl).at[jj, ii, :n].set(gl)
    return gls, scales


def gaussian_alms_to_gptg_shells(
    alms: jax.Array,
    params: jax.Array,
    scales: jax.Array,
    nside: int | None = None,
    *,
    variances: jax.Array | None = None,
    lmax: int | None = None,
    n_quad: int = 96,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    nthreads: int = 1,
    sht_backend: str = "ducc0",
) -> jax.Array:
    """Synthesise correlated Gaussian `alm`s and apply the GPTG point transform.

    When `variances` is provided, each Gaussian map is divided by `sqrt(variances[i])`
    before applying the transform so it has exact unit variance. Differentiable with
    respect to `alms`, `params`, `scales`, and `variances`.
    """
    alms = jnp.asarray(alms)
    n_shells = alms.shape[0]
    gen_lmax_eff = sht.alm_size_to_lmax(alms.shape[-1])
    lmax_eff = gen_lmax_eff if lmax is None else int(lmax)
    rdtype = sht._real_dtype(alms.dtype)
    params_arr = jnp.asarray(params, dtype=rdtype)
    if params_arr.ndim == 1:
        params_arr = jnp.broadcast_to(params_arr[None, :], (n_shells, params_arr.shape[0]))
    scales_arr = jnp.broadcast_to(jnp.asarray(scales, dtype=rdtype), (n_shells,))
    if variances is not None:
        var_arr = jnp.asarray(variances, dtype=rdtype)
        inv_std = jnp.where(var_arr > 0.0, 1.0 / jnp.sqrt(jnp.where(var_arr > 0.0, var_arr, 1.0)), 1.0)
    else:
        inv_std = jnp.ones((n_shells,), dtype=rdtype)

    grid_key = grid.lower()
    if grid_key == "healpix" and nside is None:
        raise ValueError("nside is required when grid='healpix'")
    if grid_key not in ("healpix", "gl"):
        raise ValueError(f"Unsupported grid={grid!r}; expected 'healpix' or 'GL'")

    alms_list = [x[0] for x in jnp.split(alms, n_shells, axis=0)]
    shells = []
    for i in range(n_shells):
        if grid_key == "gl":
            g_map = sht.alm2map_gl(
                alms_list[i], lmax=lmax_eff, spin=0, oversample=gl_oversample,
                nthreads=nthreads, backend=sht_backend,
            )
        else:
            g_map = sht.alm2map(alms_list[i], nside, lmax=lmax_eff, spin=0, nthreads=nthreads)
        x_map = g_map * inv_std[i]
        shells.append(transform(x_map, params_arr[i], scale=scales_arr[i], n_quad=n_quad))
    return jnp.stack(shells, axis=0)


def gptg_shells(
    shell_cls: jax.Array,
    params: jax.Array,
    latents: jax.Array,
    nside: int | None = None,
    *,
    lmax: int | None = None,
    order: int = 32,
    n_quad: int = 96,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 40,
    fix_monopole: bool = True,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    nthreads: int = 1,
    sht_backend: str = "ducc0",
) -> jax.Array:
    """Generate correlated GPTG shells from target spectra, parameters, and white noise.

    Composes `solve_gptg_spectra`, `lognormal.correlate_latents`, and
    `gaussian_alms_to_gptg_shells`. Differentiable with respect to `shell_cls`,
    `params`, and `latents`.
    """
    shell_cls = jnp.asarray(shell_cls)
    params = jnp.asarray(params)
    latents = jnp.asarray(latents)
    lmax_eff = shell_cls.shape[-1] - 1 if lmax is None else int(lmax)
    solve_dtype = jnp.float64 if jax.config.jax_enable_x64 else shell_cls.dtype
    gls, scales = solve_gptg_spectra(
        shell_cls[:, :, : lmax_eff + 1].astype(solve_dtype),
        params.astype(solve_dtype),
        order=order,
        n_quad=n_quad,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        pad=pad,
        cltol=cltol,
        maxiter=maxiter,
        fix_monopole=fix_monopole,
        nthreads=nthreads,
    )
    target_dtype = sht._real_dtype(latents.dtype) if dtype is None else jnp.dtype(dtype)
    alms = lognormal.correlate_latents(
        gls, latents.astype(target_dtype), lmax=lmax_eff,
        ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell,
    )
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T).astype(target_dtype)
    return gaussian_alms_to_gptg_shells(
        alms,
        params.astype(target_dtype),
        scales.astype(target_dtype),
        nside,
        variances=variances,
        lmax=lmax_eff,
        n_quad=n_quad,
        grid=grid,
        gl_oversample=gl_oversample,
        nthreads=nthreads,
        sht_backend=sht_backend,
    )


def fit_gptg_params(
    samples: np.ndarray,
    *,
    five_param: bool = True,
    n_quantiles: int = 512,
    z_min: float = -4.0,
    z_max: float = 5.0,
    n_quad: int = 96,
) -> np.ndarray:
    """Fit GPTG parameters `(a1, a2, x0, t[, b])` to empirical 1D samples by quantile matching.

    Matches the standardised empirical quantiles of `samples` to the normalised GPTG
    transform evaluated at Gaussian quantiles spanning `[z_min, z_max]`, using
    `scipy.optimize.least_squares` with bounds keeping the transform smooth and monotone.
    """
    from scipy.optimize import least_squares
    from scipy.special import ndtr

    vals = np.asarray(samples, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    mu = float(np.mean(vals))
    sig = float(np.std(vals))
    vals_std = (vals - mu) / sig

    z_grid = np.linspace(float(z_min), float(z_max), int(n_quantiles))
    probs = ndtr(z_grid)
    y_emp = np.quantile(vals_std, probs)

    # Initial guess from sample skewness via shifted lognormal
    skew = float(np.mean(vals_std**3))
    alpha0 = float(np.clip(abs(skew) / 3.0, 0.08, 1.0))

    xq, wq = _gauss_hermite_normal(n_quad)

    def _softplus(u):
        return np.log1p(np.exp(-np.abs(u))) + np.maximum(u, 0.0)

    def _eval_np(x, p):
        a1, a2, x0, t = p[0], p[1], p[2], p[3]
        b = p[4] if five_param else 0.0
        sl = ((a2 - a1) / t) * _softplus((x - x0) * t)
        return np.exp(a1 * x - 0.5 * a1 * a1 + sl) + b * x * np.exp(sl)

    def _resid(p):
        hq = _eval_np(xq, p)
        m = np.sum(wq * hq)
        s = np.sqrt(max(np.sum(wq * (hq - m) ** 2), 1e-30))
        y_mod = (_eval_np(z_grid, p) - m) / s
        return y_mod - y_emp

    if five_param:
        p0 = np.array([alpha0, alpha0, 0.0, 1.0, 0.0], dtype=np.float64)
        lo = np.array([1e-3, 1e-3, -4.0, 0.1, -0.5], dtype=np.float64)
        hi = np.array([2.0, 2.0, 4.0, 10.0, 1.0], dtype=np.float64)
    else:
        p0 = np.array([alpha0, alpha0, 0.0, 1.0], dtype=np.float64)
        lo = np.array([1e-3, 1e-3, -4.0, 0.1], dtype=np.float64)
        hi = np.array([2.0, 2.0, 4.0, 10.0], dtype=np.float64)

    res = least_squares(_resid, p0, bounds=(lo, hi), ftol=1e-12, xtol=1e-12, max_nfev=2000)
    return np.asarray(res.x, dtype=np.float64)


# --- Private solver with implicit differentiation --------------------------------------


@partial(jax.custom_jvp, nondiff_argnums=(2, 3, 4, 5, 6))
def _solve_gptg_cl_core(
    cl: jax.Array,
    pk: jax.Array,
    pad: int,
    cltol: float,
    maxiter: int,
    fix_monopole: bool,
    nthreads: int,
) -> jax.Array:
    """Gauss-Newton solve of `P_n L^-1(mehler(L(Z_N G), pk)) = cl`."""
    n = cl.shape[0]
    dtype = cl.dtype
    mask = jnp.ones(n, dtype=dtype)
    if fix_monopole:
        mask = mask.at[0].set(0.0)

    p1_safe = jnp.where(jnp.abs(pk[0]) > 1e-30, pk[0], jnp.asarray(1.0, dtype=dtype))
    gl0 = (cl / p1_safe) * mask

    def eval_residual(gl):
        rho = lognormal.cl2corr(jnp.pad(gl, (0, pad)), nthreads=nthreads)
        rl = lognormal.corr2cl(_mehler_poly(rho, pk), nthreads=nthreads)[:n]
        fl = (rl - cl) * mask
        return rho, fl, lognormal._scale_relerr(fl, cl)

    rho0, fl0, err0 = eval_residual(gl0)

    def outer_cond(state):
        _, _, _, err, it, converged = state
        return (it < maxiter) & (err > cltol) & (~converged)

    def outer_body(state):
        gl, rho, fl, err, it, _ = state
        ft = lognormal.cl2corr(jnp.pad(fl, (0, pad)), nthreads=nthreads)
        dt = _mehler_poly_deriv(rho, pk)
        dt_floor = jnp.maximum(jnp.max(jnp.abs(dt)) * jnp.asarray(1e-12, dtype=dtype), jnp.asarray(1e-30, dtype=dtype))
        dt_safe = jnp.where(dt >= 0.0, jnp.maximum(dt, dt_floor), jnp.minimum(dt, -dt_floor))
        xl0 = -lognormal.corr2cl(ft / dt_safe, nthreads=nthreads)[:n] * mask

        def ls_cond(ls_state):
            _, _, _, _, ls_it, improved = ls_state
            return (~improved) & (ls_it < 25)

        def ls_body(ls_state):
            xl, _, _, _, ls_it, _ = ls_state
            rho_try, fl_try, err_try = eval_residual(gl + xl)
            improved = err_try <= err
            xl_next = jnp.where(improved, xl, 0.5 * xl)
            return (xl_next, rho_try, fl_try, err_try, ls_it + 1, improved)

        init_ls = (xl0, rho, fl, err, jnp.int32(0), jnp.bool_(False))
        xl_acc, rho_new, fl_new, err_new, _, improved = jax.lax.while_loop(ls_cond, ls_body, init_ls)
        gl_new = jnp.where(improved, gl + xl_acc, gl)
        rho_new = jnp.where(improved, rho_new, rho)
        fl_new = jnp.where(improved, fl_new, fl)
        err_new = jnp.where(improved, err_new, err)
        step_small = lognormal._scale_relerr(xl_acc, gl_new) <= cltol
        return (gl_new, rho_new, fl_new, err_new, it + 1, (~improved) | step_small)

    init_state = (gl0, rho0, fl0, err0, jnp.int32(0), jnp.bool_(False))
    gl_star, _, _, _, _, _ = jax.lax.while_loop(outer_cond, outer_body, init_state)
    return gl_star


@_solve_gptg_cl_core.defjvp
def _solve_gptg_cl_jvp(pad, cltol, maxiter, fix_monopole, nthreads, primals, tangents):
    cl, pk = primals
    cl_dot, pk_dot = tangents
    gl_star = _solve_gptg_cl_core(cl, pk, pad, cltol, maxiter, fix_monopole, nthreads)

    n = cl.shape[0]
    dtype = cl.dtype
    mask = jnp.ones(n, dtype=dtype)
    if fix_monopole:
        mask = mask.at[0].set(0.0)

    ell_n = jnp.arange(n, dtype=dtype)
    sqrt_d = jnp.sqrt((2.0 * ell_n + 1.0) / (4.0 * math.pi))
    w_gl = jnp.asarray(lognormal._gl_weights(n + pad), dtype=dtype)

    rho = lognormal.cl2corr(jnp.pad(gl_star, (0, pad)), nthreads=nthreads)
    fprime = _mehler_poly_deriv(rho, pk)
    fp_floor = jnp.maximum(jnp.max(jnp.abs(fprime)) * jnp.asarray(1e-12, dtype=dtype), jnp.asarray(1e-30, dtype=dtype))
    fp_safe = jnp.where(fprime >= 0.0, jnp.maximum(fprime, fp_floor), jnp.minimum(fprime, -fp_floor))
    df_dp = lognormal.corr2cl(_mehler_poly(rho, pk_dot), nthreads=nthreads)[:n]

    def s_matvec(y):
        z = lognormal._gl_syn(jnp.pad(y * mask, (0, pad)), nthreads=nthreads)
        out = lognormal._gl_adj(w_gl * fp_safe * z, nthreads=nthreads)[:n]
        return out * mask + y * (1.0 - mask)

    def s_precond(r):
        z = lognormal._gl_syn(jnp.pad(r * mask, (0, pad)), nthreads=nthreads)
        out = lognormal._gl_adj((w_gl / fp_safe) * z, nthreads=nthreads)[:n]
        return out * mask + r * (1.0 - mask)

    rhs = mask * (cl_dot - df_dp)
    y_sol = jax.lax.custom_linear_solve(
        s_matvec, sqrt_d * rhs, solve=lambda mv, b: lognormal._pcg_spd(mv, s_precond, b), symmetric=True
    )
    return gl_star, y_sol / sqrt_d
