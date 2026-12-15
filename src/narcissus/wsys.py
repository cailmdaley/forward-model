"""Multi-band imaging-systematics weights (w_sys), diagnostics, and mock over-subtraction audits.

Pure-JAX / NumPy implementation of linear ridge, degree-2 polynomial ridge, and
spatial k-fold cross-validated neural (sysnet-style Poisson-deviance MLP) imaging-
systematics weights on HEALPix survey-property maps, with strict spatial blocking
to prevent cosmological clustering leakage and built-in mock-injection over-subtraction
audits.
"""

from __future__ import annotations

from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np


def standardize_features(
    X: np.ndarray,
    valid_mask: np.ndarray | None = None,
    clip_sigma: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize feature matrix (N_pix, N_feat) to zero mean and unit variance.

    Non-finite entries are imputed to the feature mean (0 after standardization)
    and extreme outliers are clipped at +/- clip_sigma.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if valid_mask is None:
        ref = X_arr
    else:
        ref = X_arr[np.asarray(valid_mask, dtype=bool)]
    mu = np.nanmean(ref, axis=0)
    sd = np.nanstd(ref, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
    Z = np.where(np.isfinite(X_arr), (X_arr - mu[None, :]) / sd[None, :], 0.0)
    if clip_sigma is not None and clip_sigma > 0:
        Z = np.clip(Z, -clip_sigma, clip_sigma)
    return Z, mu, sd


def assign_spatial_folds(
    pix_ring: np.ndarray,
    nside_in: int,
    nside_patch: int = 8,
    n_folds: int = 5,
    seed: int = 20261213,
) -> np.ndarray:
    """Assign HEALPix RING pixels to spatial folds grouped by coarse NSIDE patches.

    Blocking on coarse HEALPix patches (e.g. NSIDE=8 -> 7.3 deg patches) prevents
    adjacent pixels from leaking large-scale cosmological clustering across train
    and validation folds.
    """
    import healpy as hp

    if nside_in < nside_patch or (nside_in % nside_patch) != 0:
        raise ValueError(f"nside_in ({nside_in}) must be a power-of-2 multiple of nside_patch ({nside_patch})")
    pix_nest = hp.ring2nest(nside_in, np.asarray(pix_ring, dtype=np.int64))
    ratio_sq = (nside_in // nside_patch) ** 2
    patch_id = pix_nest // ratio_sq

    uniq_patches = np.unique(patch_id)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq_patches))
    patch_to_fold = np.empty(len(uniq_patches), dtype=np.int32)
    patch_to_fold[perm] = np.arange(len(uniq_patches), dtype=np.int32) % n_folds

    idx = np.searchsorted(uniq_patches, patch_id)
    return patch_to_fold[idx]


def poisson_deviance(counts: np.ndarray, mu_pred: np.ndarray) -> float:
    """Mean Poisson deviance 2 * mean(y log(y/mu) - (y - mu)) (lower is better)."""
    y = np.asarray(counts, dtype=np.float64)
    mu = np.maximum(np.asarray(mu_pred, dtype=np.float64), 1e-12)
    term = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0) - (y - mu)
    return float(2.0 * np.mean(term))


def _weights_from_rel_pred(
    rel_pred: np.ndarray,
    clip: tuple[float, float] = (0.5, 2.0),
    completeness: np.ndarray | None = None,
) -> np.ndarray:
    """Convert predicted relative density (mean ~ 1) into normalized w_sys weights."""
    w = 1.0 / np.clip(rel_pred, clip[0], clip[1])
    if completeness is not None:
        w = w / np.maximum(np.asarray(completeness, dtype=np.float64), 0.5)
    w = w / max(float(np.mean(w)), 1e-12)
    return w


def fit_ridge_wsys(
    counts: np.ndarray,
    X: np.ndarray,
    l2: float = 25.0,
    clip: tuple[float, float] = (0.5, 2.0),
    completeness: np.ndarray | None = None,
) -> dict:
    """Fit linear ridge imaging-systematics weights on standardized survey properties."""
    y = np.asarray(counts, dtype=np.float64)
    if completeness is not None:
        y_eff = y / np.maximum(np.asarray(completeness, dtype=np.float64), 0.5)
    else:
        y_eff = y
    y_mean = max(float(np.mean(y_eff)), 1e-12)
    delta = y_eff / y_mean - 1.0

    X_arr = np.asarray(X, dtype=np.float64)
    n_feat = X_arr.shape[1]
    beta = np.linalg.solve(X_arr.T @ X_arr + l2 * np.eye(n_feat), X_arr.T @ delta)
    delta_hat = X_arr @ beta
    rel_pred = np.clip(1.0 + delta_hat, clip[0], clip[1])
    w_pix = _weights_from_rel_pred(rel_pred, clip=clip, completeness=completeness)

    ss_tot = float(np.sum((delta - np.mean(delta)) ** 2))
    ss_res = float(np.sum((delta - delta_hat) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "method": "ridge",
        "weights": w_pix,
        "rel_pred": rel_pred,
        "beta": beta,
        "l2": float(l2),
        "r2": float(r2),
        "poisson_deviance": poisson_deviance(y_eff, y_mean * rel_pred),
        "w_min": float(np.min(w_pix)),
        "w_max": float(np.max(w_pix)),
        "w_std": float(np.std(w_pix)),
    }


def build_poly2_features(
    X: np.ndarray,
    interaction_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Build standardized degree-2 polynomial features (linear + quadratic + interactions)."""
    X_arr = np.asarray(X, dtype=np.float64)
    n_pix, n_feat = X_arr.shape
    cols = [X_arr, X_arr ** 2]
    idx = list(range(n_feat)) if interaction_indices is None else list(interaction_indices)
    inter = []
    for a_i, a in enumerate(idx):
        for b in idx[a_i + 1 :]:
            inter.append(X_arr[:, a] * X_arr[:, b])
    if inter:
        cols.append(np.column_stack(inter))
    Phi = np.hstack(cols)
    Phi_std, _, _ = standardize_features(Phi, clip_sigma=10.0)
    return Phi_std


def fit_poly_ridge_wsys(
    counts: np.ndarray,
    X: np.ndarray,
    fold_id: np.ndarray,
    l2_grid: Sequence[float] = (50.0, 250.0, 1000.0, 5000.0, 25000.0),
    clip: tuple[float, float] = (0.5, 2.0),
    completeness: np.ndarray | None = None,
    interaction_indices: Sequence[int] | None = None,
) -> dict:
    """Spatial k-fold CV degree-2 polynomial ridge regression (out-of-fold predictions)."""
    y = np.asarray(counts, dtype=np.float64)
    if completeness is not None:
        y_eff = y / np.maximum(np.asarray(completeness, dtype=np.float64), 0.5)
    else:
        y_eff = y
    y_mean = max(float(np.mean(y_eff)), 1e-12)
    delta = y_eff / y_mean - 1.0

    Phi = build_poly2_features(X, interaction_indices=interaction_indices)
    n_pix, n_p = Phi.shape
    folds = np.unique(fold_id)

    # Precompute per-fold Gram matrices for instant CV across l2_grid
    fold_XtX = []
    fold_Xty = []
    for f in folds:
        m = fold_id == f
        Xf = Phi[m]
        fold_XtX.append(Xf.T @ Xf)
        fold_Xty.append(Xf.T @ delta[m])
    tot_XtX = sum(fold_XtX)
    tot_Xty = sum(fold_Xty)

    best_dev = np.inf
    best_l2 = float(l2_grid[0])
    best_oof = np.ones(n_pix, dtype=np.float64)
    cv_curve = {}

    eye_p = np.eye(n_p, dtype=np.float64)
    for l2 in l2_grid:
        oof_delta = np.empty(n_pix, dtype=np.float64)
        for fi, f in enumerate(folds):
            m = fold_id == f
            XtX_tr = tot_XtX - fold_XtX[fi]
            Xty_tr = tot_Xty - fold_Xty[fi]
            beta = np.linalg.solve(XtX_tr + float(l2) * eye_p, Xty_tr)
            oof_delta[m] = Phi[m] @ beta
        rel_oof = np.clip(1.0 + oof_delta, clip[0], clip[1])
        dev = poisson_deviance(y_eff, y_mean * rel_oof)
        cv_curve[str(l2)] = round(dev, 6)
        if dev < best_dev:
            best_dev = dev
            best_l2 = float(l2)
            best_oof = rel_oof

    w_pix = _weights_from_rel_pred(best_oof, clip=clip, completeness=completeness)
    ss_tot = float(np.sum((delta - np.mean(delta)) ** 2))
    ss_res = float(np.sum((delta - (best_oof - 1.0)) ** 2))
    r2_oof = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "method": "poly2_ridge_cv",
        "weights": w_pix,
        "rel_pred": best_oof,
        "best_l2": best_l2,
        "cv_deviance_curve": cv_curve,
        "r2_oof": float(r2_oof),
        "poisson_deviance_oof": float(best_dev),
        "n_poly_features": int(n_p),
        "w_min": float(np.min(w_pix)),
        "w_max": float(np.max(w_pix)),
        "w_std": float(np.std(w_pix)),
    }


def _init_mlp_params(
    key: jax.Array,
    in_dim: int,
    hidden_dims: Sequence[int],
) -> list[tuple[jax.Array, jax.Array]]:
    params = []
    dims = [in_dim, *hidden_dims, 1]
    for i in range(len(dims) - 1):
        key, sk = jax.random.split(key)
        d_in, d_out = dims[i], dims[i + 1]
        scale = np.sqrt(2.0 / max(d_in, 1)) if i < len(dims) - 2 else 0.05
        W = jax.random.normal(sk, (d_in, d_out), dtype=jnp.float32) * scale
        b = jnp.zeros((d_out,), dtype=jnp.float32)
        params.append((W, b))
    return params


def _mlp_forward(params: list[tuple[jax.Array, jax.Array]], x: jax.Array) -> jax.Array:
    h = x
    for W, b in params[:-1]:
        h = jax.nn.silu(h @ W + b)
    W_last, b_last = params[-1]
    out = (h @ W_last + b_last).squeeze(-1)
    return jnp.clip(out, -1.5, 1.5)


def fit_mlp_sysnet_wsys(
    counts: np.ndarray,
    X: np.ndarray,
    fold_id: np.ndarray,
    hidden_dims: Sequence[int] = (32, 16),
    l2: float = 5e-3,
    lr: float = 3e-3,
    n_epochs: int = 80,
    batch_size: int = 16384,
    n_ensemble: int = 2,
    seed: int = 20261213,
    clip: tuple[float, float] = (0.5, 2.0),
    completeness: np.ndarray | None = None,
) -> dict:
    """Spatial k-fold cross-validated neural (sysnet-style Poisson-deviance MLP) w_sys.

    Each sky pixel's weight is predicted strictly out-of-fold by an ensemble of MLPs
    trained with Poisson deviance loss + L2 weight decay and early stopping on
    spatially-blocked validation folds.
    """
    y = np.asarray(counts, dtype=np.float64)
    if completeness is not None:
        y_eff = y / np.maximum(np.asarray(completeness, dtype=np.float64), 0.5)
    else:
        y_eff = y
    y_mean = max(float(np.mean(y_eff)), 1e-12)
    y_norm = (y_eff / y_mean).astype(np.float32)
    X_f32 = np.asarray(X, dtype=np.float32)
    n_pix, n_feat = X_f32.shape
    folds = np.unique(fold_id)

    @jax.jit
    def loss_fn(params, xb, yb):
        log_mu = _mlp_forward(params, xb)
        mu = jnp.exp(log_mu)
        # Poisson NLL up to additive constant: mean(mu - y * log_mu)
        nll = jnp.mean(mu - yb * log_mu)
        reg = sum(jnp.sum(W ** 2) for W, _ in params)
        return nll + l2 * reg

    @jax.jit
    def adam_step(params, m_state, v_state, step, xb, yb):
        loss, grads = jax.value_and_grad(loss_fn)(params, xb, yb)
        b1, b2, eps = 0.9, 0.999, 1e-8
        new_params, new_m, new_v = [], [], []
        for (W, b), (gW, gb), (mW, mb), (vW, vb) in zip(params, grads, m_state, v_state):
            mW = b1 * mW + (1.0 - b1) * gW
            mb = b1 * mb + (1.0 - b1) * gb
            vW = b2 * vW + (1.0 - b2) * (gW ** 2)
            vb = b2 * vb + (1.0 - b2) * (gb ** 2)
            mW_hat = mW / (1.0 - b1 ** step)
            mb_hat = mb / (1.0 - b1 ** step)
            vW_hat = vW / (1.0 - b2 ** step)
            vb_hat = vb / (1.0 - b2 ** step)
            new_params.append((W - lr * mW_hat / (jnp.sqrt(vW_hat) + eps), b - lr * mb_hat / (jnp.sqrt(vb_hat) + eps)))
            new_m.append((mW, mb))
            new_v.append((vW, vb))
        return new_params, new_m, new_v, loss

    @jax.jit
    def predict_mu(params, x):
        return jnp.exp(_mlp_forward(params, x))

    oof_pred = np.zeros(n_pix, dtype=np.float64)
    val_devs = []
    rng_np = np.random.default_rng(seed)

    for fi, f in enumerate(folds):
        val_m = fold_id == f
        tr_idx = np.flatnonzero(~val_m)
        va_idx = np.flatnonzero(val_m)
        X_va_j = jnp.asarray(X_f32[va_idx])
        y_va_np = y_eff[va_idx]

        fold_ens_pred = np.zeros(len(va_idx), dtype=np.float64)
        for ens in range(n_ensemble):
            key = jax.random.PRNGKey(seed + 1000 * fi + 37 * ens)
            params = _init_mlp_params(key, n_feat, hidden_dims)
            m_st = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in params]
            v_st = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in params]

            best_va = np.inf
            best_pred = np.ones(len(va_idx), dtype=np.float64)
            step = 0
            patience = 12
            no_imp = 0

            for ep in range(n_epochs):
                perm = rng_np.permutation(tr_idx)
                for s in range(0, len(perm), batch_size):
                    b_idx = perm[s : s + batch_size]
                    if len(b_idx) < 32:
                        continue
                    step += 1
                    params, m_st, v_st, _ = adam_step(
                        params, m_st, v_st, step,
                        jnp.asarray(X_f32[b_idx]),
                        jnp.asarray(y_norm[b_idx]),
                    )
                if (ep + 1) % 4 == 0 or ep == n_epochs - 1:
                    pred_va = np.asarray(predict_mu(params, X_va_j), dtype=np.float64)
                    pred_va_c = np.clip(pred_va, clip[0], clip[1])
                    dev_va = poisson_deviance(y_va_np, y_mean * pred_va_c)
                    if dev_va < best_va - 1e-5:
                        best_va = dev_va
                        best_pred = pred_va_c
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break
            fold_ens_pred += best_pred / n_ensemble
        oof_pred[va_idx] = fold_ens_pred
        val_devs.append(poisson_deviance(y_va_np, y_mean * fold_ens_pred))

    oof_pred = np.clip(oof_pred, clip[0], clip[1])
    w_pix = _weights_from_rel_pred(oof_pred, clip=clip, completeness=completeness)
    delta = y_eff / y_mean - 1.0
    ss_tot = float(np.sum((delta - np.mean(delta)) ** 2))
    ss_res = float(np.sum((delta - (oof_pred - 1.0)) ** 2))
    r2_oof = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "method": "mlp_sysnet_cv",
        "weights": w_pix,
        "rel_pred": oof_pred,
        "hidden_dims": list(hidden_dims),
        "l2": float(l2),
        "r2_oof": float(r2_oof),
        "poisson_deviance_oof": poisson_deviance(y_eff, y_mean * oof_pred),
        "fold_deviances": [round(float(d), 6) for d in val_devs],
        "w_min": float(np.min(w_pix)),
        "w_max": float(np.max(w_pix)),
        "w_std": float(np.std(w_pix)),
    }


def diagnose_property_importance(
    counts: np.ndarray,
    X: np.ndarray,
    feature_names: Sequence[str],
    l2: float = 25.0,
    completeness: np.ndarray | None = None,
) -> dict:
    """Rank which survey-property maps drive pixel-density variance.

    Computes single-feature R^2, standardized linear slope, and drop-one-feature
    Delta R^2 against the full linear ridge fit.
    """
    y = np.asarray(counts, dtype=np.float64)
    if completeness is not None:
        y_eff = y / np.maximum(np.asarray(completeness, dtype=np.float64), 0.5)
    else:
        y_eff = y
    y_mean = max(float(np.mean(y_eff)), 1e-12)
    delta = y_eff / y_mean - 1.0
    ss_tot = max(float(np.sum((delta - np.mean(delta)) ** 2)), 1e-12)

    X_arr = np.asarray(X, dtype=np.float64)
    n_feat = X_arr.shape[1]
    full_fit = fit_ridge_wsys(y, X_arr, l2=l2, completeness=completeness)
    r2_full = full_fit["r2"]

    rows = []
    for j, name in enumerate(feature_names):
        xj = X_arr[:, j]
        slope = float(np.dot(xj, delta) / max(float(np.dot(xj, xj)) + l2, 1e-12))
        r2_single = 1.0 - float(np.sum((delta - slope * xj) ** 2)) / ss_tot
        if n_feat > 1:
            keep = [k for k in range(n_feat) if k != j]
            r2_without = fit_ridge_wsys(y, X_arr[:, keep], l2=l2, completeness=completeness)["r2"]
            delta_r2_drop = r2_full - r2_without
        else:
            delta_r2_drop = r2_full
        rows.append({
            "feature": str(name),
            "slope_std": round(slope, 5),
            "r2_single": round(float(r2_single), 6),
            "delta_r2_drop": round(float(delta_r2_drop), 6),
        })
    rows.sort(key=lambda r: r["r2_single"], reverse=True)
    return {
        "r2_full_linear": round(float(r2_full), 6),
        "ranked_features": rows,
    }


def audit_wsys_over_subtraction(
    pix_ring: np.ndarray,
    nside: int,
    X: np.ndarray,
    fold_id: np.ndarray,
    cl_gg: np.ndarray,
    n_bar_pix: float,
    fit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], dict],
    sys_rel_map: np.ndarray | None = None,
    n_mocks: int = 8,
    ell_edges: Sequence[int] = (20, 60, 120, 250, 500, 1000),
    seed: int = 20261213,
) -> dict:
    """Mock-injection audit of w_sys over-subtraction (mode removal) & recovery bias.

    Generates lognormal HEALPix clustering mocks on the exact survey mask with input
    angular power spectrum `cl_gg`, multiplies by `sys_rel_map` (or 1.0 for pure-LSS
    null-systematics mocks), draws Poisson galaxy counts, fits `fit_fn(counts, X, fold_id)`,
    and compares pseudo-C_ell of the weighted map against the true uncontaminated mock.
    """
    import healpy as hp

    npix = hp.nside2npix(nside)
    pix_arr = np.asarray(pix_ring, dtype=np.int64)
    mask = np.zeros(npix, dtype=np.float64)
    mask[pix_arr] = 1.0
    f_sky = float(len(pix_arr)) / npix
    lmax = int(min(max(ell_edges), len(cl_gg) - 1, 2 * nside))
    cl_in = np.asarray(cl_gg[: lmax + 1], dtype=np.float64)

    sys_mod = np.ones(len(pix_arr), dtype=np.float64) if sys_rel_map is None else np.asarray(sys_rel_map, dtype=np.float64)
    rng = np.random.default_rng(seed)

    n_bins = len(ell_edges) - 1
    rel_bias_bins = np.zeros((n_mocks, n_bins), dtype=np.float64)
    raw_bias_bins = np.zeros((n_mocks, n_bins), dtype=np.float64)
    ells = np.arange(lmax + 1)

    for m_i in range(n_mocks):
        # Generate Gaussian field with cl_in, then lognormal transform preserving variance
        np.random.seed(int(rng.integers(0, 2**31 - 1)))
        g_map = hp.synfast(cl_in, nside, lmax=lmax, new=True, verbose=False)
        g_m = g_map[pix_arr]
        g_m = g_m - np.mean(g_m)
        var_g = max(float(np.var(g_m)), 1e-8)
        ln_delta = np.exp(g_m - 0.5 * var_g) - 1.0
        # Clip extreme tails while preserving mean 0
        ln_delta = np.clip(ln_delta, -0.95, 20.0)
        ln_delta = ln_delta - np.mean(ln_delta)

        # Uncontaminated true Poisson realization
        mu_true = np.maximum(n_bar_pix * (1.0 + ln_delta), 1e-6)
        cnt_true = rng.poisson(mu_true).astype(np.float64)
        # Contaminated realization (with sys_mod)
        mu_obs = np.maximum(mu_true * sys_mod, 1e-6)
        cnt_obs = rng.poisson(mu_obs).astype(np.float64) if sys_rel_map is not None else cnt_true.copy()

        res = fit_fn(cnt_obs, X, fold_id)
        w = res["weights"]

        # Pseudo-C_ell on mask (shot-noise subtracted)
        def pcell(cnt_arr, w_arr=None):
            if w_arr is not None:
                val = cnt_arr * w_arr
                shot = float(np.sum(cnt_arr * (w_arr ** 2)) / max(float(np.sum(val)) ** 2, 1e-12)) * (4.0 * np.pi * f_sky)
            else:
                val = cnt_arr
                shot = float(np.sum(cnt_arr) / max(float(np.sum(val)) ** 2, 1e-12)) * (4.0 * np.pi * f_sky)
            mean_v = max(float(np.mean(val)), 1e-12)
            full_map = np.zeros(npix, dtype=np.float64)
            full_map[pix_arr] = val / mean_v - 1.0
            cl_p = hp.anafast(full_map, lmax=lmax) / f_sky - shot
            return cl_p

        cl_true = pcell(cnt_true)
        cl_raw = pcell(cnt_obs)
        cl_corr = pcell(cnt_obs, w)

        for b in range(n_bins):
            mb = (ells >= ell_edges[b]) & (ells < ell_edges[b + 1])
            ref = max(float(np.mean(cl_true[mb])), 1e-10)
            rel_bias_bins[m_i, b] = float(np.mean(cl_corr[mb] - cl_true[mb])) / ref
            raw_bias_bins[m_i, b] = float(np.mean(cl_raw[mb] - cl_true[mb])) / ref

    mean_rel = np.mean(rel_bias_bins, axis=0)
    err_rel = np.std(rel_bias_bins, axis=0, ddof=1) / np.sqrt(max(n_mocks, 1))
    mean_raw = np.mean(raw_bias_bins, axis=0)
    return {
        "n_mocks": int(n_mocks),
        "has_injected_sys": sys_rel_map is not None,
        "ell_edges": [int(e) for e in ell_edges],
        "mean_frac_bias_corrected": [round(float(x), 4) for x in mean_rel],
        "err_frac_bias_corrected": [round(float(x), 4) for x in err_rel],
        "mean_frac_bias_raw": [round(float(x), 4) for x in mean_raw],
        "max_abs_frac_bias_corrected": round(float(np.max(np.abs(mean_rel))), 4),
    }
