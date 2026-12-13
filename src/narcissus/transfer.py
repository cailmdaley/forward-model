"""Pure-JAX joint transfer-function emulator for galaxy survey forward modelling.

Implements the `TransferFunction` protocol from `narcissus.contracts.transfer`
with three coupled, auditable layers:

1. Local crowding/blending feature extractor (`extract_local_blend_features`)
   using a 3D unit-sphere `cKDTree` within a configurable angular radius.
2. Calibrated local-blending detection probability `P_det` (2-layer JAX MLP)
   trained by binary cross-entropy on matched injection tables.
3. Non-Gaussian conditional affine-coupling normalizing flow (pure JAX) mapping
   truth fluxes, sizes, sky conditions, and local-blending features to measured
   `(flux, flux_err, hlr_obs)` residuals, paired with an explicit auditable
   spin-2 shear-response layer (`ShearResponseParams`) fitted from paired
   sheared injection arms.

All weights and convention metadata serialize to a single pickle-free JSON file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.spatial import cKDTree

from narcissus.contracts.transfer import (
    DetectionMode,
    LocalBlendFeatures,
    LocalBlendMode,
    ShearResponseParams,
    TransferOutput,
)
from narcissus.contracts.truth import EllipticityType, SCHEMA_VERSION, Spin2Convention

_ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)


def extract_local_blend_features(
    ra: np.ndarray | jax.Array,
    dec: np.ndarray | jax.Array,
    flux: np.ndarray | jax.Array,
    *,
    radius_arcsec: float = 5.0,
    soft_arcsec: float = 0.5,
) -> LocalBlendFeatures:
    """Compute per-object local crowding features within `radius_arcsec`.

    Uses a 3D unit-sphere `cKDTree` over `(ra, dec)` in degrees to compute:
    - `neighbor_sb`: kernel-weighted neighbor flux density `sum_j F_j / (d_ij^2 + soft^2)`
    - `d1_arcsec`, `flux_ratio_1`: distance and `F_1 / max(F_i, 1e-6)` to nearest neighbor
    - `d2_arcsec`, `flux_ratio_2`: distance and `F_2 / max(F_i, 1e-6)` to second-nearest neighbor

    Isolated objects (no neighbors within `radius_arcsec`) receive `neighbor_sb = 0`,
    `d1_arcsec = d2_arcsec = radius_arcsec`, and `flux_ratio_1 = flux_ratio_2 = 0`.
    """
    ra_np = np.asarray(ra, dtype=np.float64)
    dec_np = np.asarray(dec, dtype=np.float64)
    flux_np = np.maximum(np.asarray(flux, dtype=np.float64), 0.0)
    n_obj = ra_np.shape[0]
    if n_obj == 0:
        z = jnp.zeros((0,), dtype=jnp.float32)
        return LocalBlendFeatures(
            neighbor_sb=z,
            d1_arcsec=z,
            flux_ratio_1=z,
            d2_arcsec=z,
            flux_ratio_2=z,
        )

    ra_rad = np.deg2rad(ra_np)
    dec_rad = np.deg2rad(dec_np)
    cos_dec = np.cos(dec_rad)
    xyz = np.column_stack(
        (cos_dec * np.cos(ra_rad), cos_dec * np.sin(ra_rad), np.sin(dec_rad))
    )
    tree = cKDTree(xyz)
    chord_max = 2.0 * math.sin(0.5 * radius_arcsec * _ARCSEC_TO_RAD)

    # Nearest 2 neighbors (k=3 includes self)
    k_query = min(3, n_obj)
    dists, idxs = tree.query(xyz, k=k_query, distance_upper_bound=chord_max)
    if k_query == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    d1 = np.full(n_obj, radius_arcsec, dtype=np.float64)
    d2 = np.full(n_obj, radius_arcsec, dtype=np.float64)
    fr1 = np.zeros(n_obj, dtype=np.float64)
    fr2 = np.zeros(n_obj, dtype=np.float64)
    safe_flux = np.maximum(flux_np, 1e-6)

    if k_query >= 2:
        valid1 = np.isfinite(dists[:, 1]) & (idxs[:, 1] < n_obj)
        ang1 = 2.0 * np.arcsin(np.clip(0.5 * np.where(valid1, dists[:, 1], 0.0), 0.0, 1.0))
        d1 = np.where(valid1, ang1 / _ARCSEC_TO_RAD, radius_arcsec)
        idx1_safe = np.where(valid1, idxs[:, 1], 0)
        fr1 = np.where(valid1, flux_np[idx1_safe] / safe_flux, 0.0)

    if k_query >= 3:
        valid2 = np.isfinite(dists[:, 2]) & (idxs[:, 2] < n_obj)
        ang2 = 2.0 * np.arcsin(np.clip(0.5 * np.where(valid2, dists[:, 2], 0.0), 0.0, 1.0))
        d2 = np.where(valid2, ang2 / _ARCSEC_TO_RAD, radius_arcsec)
        idx2_safe = np.where(valid2, idxs[:, 2], 0)
        fr2 = np.where(valid2, flux_np[idx2_safe] / safe_flux, 0.0)

    # Kernel-weighted neighbor surface brightness over all pairs within radius_arcsec
    pairs = tree.query_pairs(r=chord_max, output_type="ndarray")
    neighbor_sb = np.zeros(n_obj, dtype=np.float64)
    if pairs.size > 0:
        i_idx = pairs[:, 0]
        j_idx = pairs[:, 1]
        diff = xyz[i_idx] - xyz[j_idx]
        chord = np.sqrt(np.sum(diff * diff, axis=-1))
        ang_arcsec = (
            2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)) / _ARCSEC_TO_RAD
        )
        kernel = 1.0 / (ang_arcsec * ang_arcsec + soft_arcsec * soft_arcsec)
        np.add.at(neighbor_sb, i_idx, flux_np[j_idx] * kernel)
        np.add.at(neighbor_sb, j_idx, flux_np[i_idx] * kernel)

    return LocalBlendFeatures(
        neighbor_sb=jnp.asarray(neighbor_sb, dtype=jnp.float32),
        d1_arcsec=jnp.asarray(d1, dtype=jnp.float32),
        flux_ratio_1=jnp.asarray(fr1, dtype=jnp.float32),
        d2_arcsec=jnp.asarray(d2, dtype=jnp.float32),
        flux_ratio_2=jnp.asarray(fr2, dtype=jnp.float32),
    )


def fit_shear_response_paired(
    e1_p: np.ndarray | jax.Array,
    e1_m: np.ndarray | jax.Array,
    *,
    dg1: float,
    e2_p: np.ndarray | jax.Array | None = None,
    e2_m: np.ndarray | jax.Array | None = None,
    dg2: float | None = None,
    weight: np.ndarray | jax.Array | None = None,
    psf_e1: np.ndarray | jax.Array | None = None,
    psf_e2: np.ndarray | jax.Array | None = None,
    spin2: Spin2Convention = Spin2Convention.IAU,
) -> ShearResponseParams:
    """Fit explicit spin-2 shear-response parameters from paired sheared arms.

    Uses common-random-number (CRN) cancellation on `(e_p - e_m) / (2 * dg)` for
    multiplicative bias `m`, and weighted least squares on the paired mean
    `0.5 * (e_p + e_m) = c + alpha_psf * e_psf` for additive bias and PSF leakage.
    """
    e1p = np.asarray(e1_p, dtype=np.float64)
    e1m = np.asarray(e1_m, dtype=np.float64)
    if e1p.shape != e1m.shape or e1p.ndim != 1:
        raise ValueError(f"e1_p and e1_m must be matching 1D arrays, got {e1p.shape}, {e1m.shape}")
    if dg1 == 0.0:
        raise ValueError("dg1 must be non-zero.")

    w = np.ones_like(e1p) if weight is None else np.asarray(weight, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("Total weight must be positive.")

    r1 = float(np.sum(w * (e1p - e1m)) / (2.0 * dg1 * w_sum))
    e1_mean = 0.5 * (e1p + e1m)

    if e2_p is not None and e2_m is not None:
        e2p = np.asarray(e2_p, dtype=np.float64)
        e2m = np.asarray(e2_m, dtype=np.float64)
        dg2_val = dg1 if dg2 is None else float(dg2)
        if dg2_val != 0.0:
            r2 = float(np.sum(w * (e2p - e2m)) / (2.0 * dg2_val * w_sum))
            m_val = 0.5 * (r1 + r2) - 1.0
        else:
            m_val = r1 - 1.0
        e2_mean = 0.5 * (e2p + e2m)
    else:
        m_val = r1 - 1.0
        e2_mean = np.zeros_like(e1_mean)

    # Fit c1, c2, alpha_psf via weighted linear regression
    if psf_e1 is not None and psf_e2 is not None:
        p1 = np.asarray(psf_e1, dtype=np.float64)
        p2 = np.asarray(psf_e2, dtype=np.float64)
        # Joint scalar alpha_psf across both components
        p1_bar = float(np.sum(w * p1) / w_sum)
        p2_bar = float(np.sum(w * p2) / w_sum)
        e1_bar = float(np.sum(w * e1_mean) / w_sum)
        e2_bar = float(np.sum(w * e2_mean) / w_sum)
        num = float(
            np.sum(w * (p1 - p1_bar) * (e1_mean - e1_bar))
            + np.sum(w * (p2 - p2_bar) * (e2_mean - e2_bar))
        )
        den = float(np.sum(w * (p1 - p1_bar) ** 2) + np.sum(w * (p2 - p2_bar) ** 2))
        alpha_val = num / den if den > 1e-18 else 0.0
        c1_val = e1_bar - alpha_val * p1_bar
        c2_val = e2_bar - alpha_val * p2_bar
        res1 = e1_mean - (c1_val + alpha_val * p1)
        res2 = e2_mean - (c2_val + alpha_val * p2)
    else:
        alpha_val = 0.0
        c1_val = float(np.sum(w * e1_mean) / w_sum)
        c2_val = float(np.sum(w * e2_mean) / w_sum)
        res1 = e1_mean - c1_val
        res2 = e2_mean - c2_val

    var_e = float(0.5 * (np.sum(w * res1 * res1) + np.sum(w * res2 * res2)) / w_sum)
    sigma_e = math.sqrt(max(var_e, 1e-8))

    return ShearResponseParams(
        m=jnp.asarray(m_val, dtype=jnp.float32),
        c1=jnp.asarray(c1_val, dtype=jnp.float32),
        c2=jnp.asarray(c2_val, dtype=jnp.float32),
        alpha_psf=jnp.asarray(alpha_val, dtype=jnp.float32),
        shape_noise_sigma=jnp.asarray(sigma_e, dtype=jnp.float32),
        spin2=spin2,
    )


# ---------------------------------------------------------------------------
# Pure-JAX MLP and Conditional Affine-Coupling Normalizing Flow helpers
# ---------------------------------------------------------------------------

def _init_mlp(key: jax.Array, dims: Sequence[int]) -> list[dict[str, jax.Array]]:
    keys = jax.random.split(key, len(dims) - 1)
    layers: list[dict[str, jax.Array]] = []
    for k, (d_in, d_out) in zip(keys, zip(dims[:-1], dims[1:]), strict=True):
        scale = math.sqrt(2.0 / max(d_in, 1))
        w = jax.random.normal(k, (d_in, d_out), dtype=jnp.float32) * scale
        b = jnp.zeros((d_out,), dtype=jnp.float32)
        layers.append({"w": w, "b": b})
    return layers


def _apply_mlp(layers: Sequence[Mapping[str, jax.Array]], x: jax.Array) -> jax.Array:
    h = x
    for layer in layers[:-1]:
        h = jax.nn.silu(h @ layer["w"] + layer["b"])
    last = layers[-1]
    return h @ last["w"] + last["b"]


def _coupling_mask(idx: int, dim: int) -> jax.Array:
    mask = np.array([(i + idx) % 2 for i in range(dim)], dtype=np.float32)
    if np.all(mask == 0.0):
        mask[0] = 1.0
    if np.all(mask == 1.0):
        mask[-1] = 0.0
    return jnp.asarray(mask)


def _init_coupling_flow(
    key: jax.Array,
    dim: int,
    cond_dim: int,
    n_layers: int = 4,
    hidden: int = 32,
) -> list[list[dict[str, jax.Array]]]:
    keys = jax.random.split(key, n_layers)
    flow_layers: list[list[dict[str, jax.Array]]] = []
    for k in keys:
        net = _init_mlp(k, [dim + cond_dim, hidden, hidden, 2 * dim])
        # Zero-init final layer so the flow starts as the identity map
        net[-1]["w"] = jnp.zeros_like(net[-1]["w"])
        net[-1]["b"] = jnp.zeros_like(net[-1]["b"])
        flow_layers.append(net)
    return flow_layers


def _flow_forward(
    flow_layers: Sequence[Sequence[Mapping[str, jax.Array]]], y: jax.Array, cond: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Map data `y` -> base Gaussian `z` and return `(z, log_det_jac)`."""
    z = y
    dim = int(y.shape[-1])
    log_det = jnp.zeros(y.shape[:-1], dtype=y.dtype)
    for idx, net in enumerate(flow_layers):
        m = _coupling_mask(idx, dim)
        z_masked = z * m
        st = _apply_mlp(net, jnp.concatenate([z_masked, cond], axis=-1))
        s, t = jnp.split(st, 2, axis=-1)
        s = 2.5 * jnp.tanh(s / 2.5) * (1.0 - m)
        t = t * (1.0 - m)
        z = z_masked + (1.0 - m) * (z * jnp.exp(s) + t)
        log_det = log_det + jnp.sum(s, axis=-1)
    return z, log_det


def _flow_inverse(
    flow_layers: Sequence[Sequence[Mapping[str, jax.Array]]], z: jax.Array, cond: jax.Array
) -> jax.Array:
    """Map base Gaussian `z` -> data `y`."""
    y = z
    dim = int(z.shape[-1])
    for idx in range(len(flow_layers) - 1, -1, -1):
        net = flow_layers[idx]
        m = _coupling_mask(idx, dim)
        y_masked = y * m
        st = _apply_mlp(net, jnp.concatenate([y_masked, cond], axis=-1))
        s, t = jnp.split(st, 2, axis=-1)
        s = 2.5 * jnp.tanh(s / 2.5) * (1.0 - m)
        t = t * (1.0 - m)
        y = y_masked + (1.0 - m) * ((y - t) * jnp.exp(-s))
    return y


def _build_conditioning_matrix(
    truth: Mapping[str, jax.Array],
    sky_cond: Mapping[str, jax.Array],
    bands: tuple[str, ...],
    local_blend: LocalBlendFeatures | None,
    *,
    psf_hlr_default: float = 0.35,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Assemble per-object conditioning features `(cond_raw, flux_true, psf_hlr)`."""
    flux_true = jnp.stack([jnp.asarray(truth[f"flux_{b}"], dtype=jnp.float32) for b in bands], axis=-1)
    n_obj = flux_true.shape[0]
    log_flux = jnp.log10(jnp.maximum(flux_true, 1e-3))

    hlr_raw = jnp.asarray(truth["hlr"], dtype=jnp.float32)
    hlr_clean = jnp.where(jnp.isfinite(hlr_raw) & (hlr_raw > 0.0), hlr_raw, 0.05)
    log_hlr = jnp.log10(jnp.maximum(hlr_clean, 1e-3))[:, None]

    def _sky_col(name: str, default: float) -> jax.Array:
        if name in sky_cond:
            val = jnp.asarray(sky_cond[name], dtype=jnp.float32)
            return jnp.broadcast_to(val, (n_obj,))[:, None]
        return jnp.full((n_obj, 1), default, dtype=jnp.float32)

    seeing = _sky_col("seeing_fwhm", 2.0 * psf_hlr_default)
    sky_bg = _sky_col("sky_bg", 0.0)
    ebv = _sky_col("ebv_dust", 0.03)
    psf_hlr = 0.5 * seeing[:, 0]

    if local_blend is not None:
        nb_sb = jnp.log1p(jnp.maximum(jnp.asarray(local_blend.neighbor_sb, dtype=jnp.float32), 0.0))[:, None]
        d1 = jnp.log10(jnp.maximum(jnp.asarray(local_blend.d1_arcsec, dtype=jnp.float32), 0.05))[:, None]
        fr1 = jnp.log1p(jnp.maximum(jnp.asarray(local_blend.flux_ratio_1, dtype=jnp.float32), 0.0))[:, None]
    else:
        nb_sb = jnp.zeros((n_obj, 1), dtype=jnp.float32)
        d1 = jnp.full((n_obj, 1), math.log10(5.0), dtype=jnp.float32)
        fr1 = jnp.zeros((n_obj, 1), dtype=jnp.float32)

    cond_raw = jnp.concatenate([log_flux, log_hlr, seeing, sky_bg, ebv, nb_sb, d1, fr1], axis=-1)
    return cond_raw, flux_true, psf_hlr


@dataclass(frozen=True)
class JointTransferEmulator:
    """Pure-JAX non-Gaussian joint transfer-function emulator.

    Implements the `TransferFunction` protocol from `narcissus.contracts.transfer`:
    - Calibrated local-blending `P_det` MLP
    - Conditional affine-coupling normalizing flow for `(flux, flux_err, hlr_obs)`
    - Explicit auditable `ShearResponseParams` spin-2 layer (+ optional `beta_psf`, `eta_psf`)
    """

    spin2: Spin2Convention
    ellipticity_type: EllipticityType
    bands: tuple[str, ...]
    detection_bands: tuple[str, ...]
    local_blend_mode: LocalBlendMode
    shear_response: ShearResponseParams
    cond_mean: jax.Array
    cond_std: jax.Array
    obs_mean: jax.Array
    obs_std: jax.Array
    pdet_params: list[dict[str, jax.Array]]
    flow_params: list[dict[str, Any]]
    flux_err_floor: float = 0.25
    flux_err_rel: float = 0.05
    psf_hlr_default: float = 0.35
    beta_psf: float = 0.0
    eta_psf: float = 0.0

    def _standardize_cond(
        self,
        truth: Mapping[str, jax.Array],
        sky_cond: Mapping[str, jax.Array],
        local_blend: LocalBlendFeatures | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        cond_raw, flux_true, psf_hlr = _build_conditioning_matrix(
            truth, sky_cond, self.bands, local_blend, psf_hlr_default=self.psf_hlr_default
        )
        cond_norm = (cond_raw - self.cond_mean) / self.cond_std
        return cond_norm, flux_true, psf_hlr

    def _nominal_flux_err(self, flux_true: jax.Array) -> jax.Array:
        pos = jnp.maximum(flux_true, 0.0)
        return jnp.sqrt(self.flux_err_floor**2 + (self.flux_err_rel * pos) ** 2)

    def detection_prob(
        self,
        truth: Mapping[str, jax.Array],
        sky_cond: Mapping[str, jax.Array],
        local_blend: LocalBlendFeatures | None = None,
    ) -> jax.Array:
        """Evaluate calibrated local-blending detection probability `P_det` in `(0, 1)`."""
        cond_norm, _, _ = self._standardize_cond(truth, sky_cond, local_blend)
        logits = _apply_mlp(self.pdet_params, cond_norm)[..., 0]
        return jax.nn.sigmoid(logits)

    def apply(
        self,
        truth: Mapping[str, jax.Array],
        sky_cond: Mapping[str, jax.Array],
        *,
        key: jax.Array | None = None,
        local_blend: LocalBlendFeatures | None = None,
        detection_mode: DetectionMode = DetectionMode.EXPECTED_WEIGHT,
    ) -> TransferOutput:
        """Apply the joint transfer emulator to projected `TruthCatalog` JAX arrays."""
        if not isinstance(detection_mode, DetectionMode):
            raise ValueError(f"detection_mode must be a DetectionMode, got {detection_mode!r}")
        if detection_mode is DetectionMode.BERNOULLI and key is None:
            raise ValueError("A JAX PRNG `key` is required when detection_mode='bernoulli'.")

        cond_norm, flux_true, psf_hlr = self._standardize_cond(truth, sky_cond, local_blend)
        p_det = jax.nn.sigmoid(_apply_mlp(self.pdet_params, cond_norm)[..., 0])

        n_obj, n_bands = flux_true.shape
        obs_dim = 2 * n_bands + 1
        base_weight = (
            jnp.asarray(truth["weight"], dtype=jnp.float32)
            if "weight" in truth
            else jnp.ones((n_obj,), dtype=jnp.float32)
        )

        if key is not None:
            k_det, k_flow, k_e = jax.random.split(key, 3)
            z_flow = jax.random.normal(k_flow, shape=(n_obj, obs_dim), dtype=jnp.float32)
            z_e = jax.random.normal(k_e, shape=(n_obj, 2), dtype=jnp.float32)
        else:
            k_det = None
            z_flow = jnp.zeros((n_obj, obs_dim), dtype=jnp.float32)
            z_e = jnp.zeros((n_obj, 2), dtype=jnp.float32)

        if detection_mode is DetectionMode.BERNOULLI:
            assert k_det is not None
            detected = jax.random.bernoulli(k_det, p_det)
            weight = base_weight * detected.astype(base_weight.dtype)
        else:
            detected = None
            weight = base_weight * p_det

        # Inverse flow: base Gaussian -> standardized observable residuals
        y_norm = _flow_inverse(self.flow_params, z_flow, cond_norm)
        y = y_norm * self.obs_std + self.obs_mean

        nom_err = self._nominal_flux_err(flux_true)
        u_flux = y[:, :n_bands]
        log_err_ratio = jnp.clip(y[:, n_bands : 2 * n_bands], -3.0, 3.0)
        log_hlr_ratio = jnp.clip(y[:, 2 * n_bands], -3.0, 3.0)

        flux_obs = flux_true + u_flux * nom_err
        flux_err = nom_err * jnp.exp(log_err_ratio)

        hlr_raw = jnp.asarray(truth["hlr"], dtype=jnp.float32)
        hlr_clean = jnp.where(jnp.isfinite(hlr_raw) & (hlr_raw > 0.0), hlr_raw, 0.0)
        hlr_nom = jnp.sqrt(hlr_clean**2 + psf_hlr**2)
        hlr_obs = hlr_nom * jnp.exp(log_hlr_ratio)

        det_idx = [
            self.bands.index(b) for b in (self.detection_bands or self.bands) if b in self.bands
        ]
        snr_sq = jnp.sum(
            (jnp.maximum(flux_obs[:, det_idx], 0.0) / jnp.maximum(flux_err[:, det_idx], 1e-6)) ** 2,
            axis=-1,
        )
        snr = jnp.sqrt(jnp.maximum(snr_sq, 1e-12))

        # Explicit auditable spin-2 shear-response layer
        sr = self.shear_response
        gamma1 = jnp.asarray(truth["gamma1"], dtype=jnp.float32)
        gamma2 = jnp.asarray(truth["gamma2"], dtype=jnp.float32)
        if "kappa" in truth:
            inv_one_minus_k = 1.0 / (1.0 - jnp.asarray(truth["kappa"], dtype=jnp.float32))
            g1 = gamma1 * inv_one_minus_k
            g2 = gamma2 * inv_one_minus_k
        else:
            g1 = gamma1
            g2 = gamma2

        psf_e1 = jnp.asarray(sky_cond["psf_e1"], dtype=jnp.float32) if "psf_e1" in sky_cond else 0.0
        psf_e2 = jnp.asarray(sky_cond["psf_e2"], dtype=jnp.float32) if "psf_e2" in sky_cond else 0.0
        dg_psf1 = jnp.asarray(sky_cond["star_dg1"], dtype=jnp.float32) if "star_dg1" in sky_cond else 0.0
        dg_psf2 = jnp.asarray(sky_cond["star_dg2"], dtype=jnp.float32) if "star_dg2" in sky_cond else 0.0
        q_psf1 = jnp.asarray(sky_cond["psf_q1"], dtype=jnp.float32) if "psf_q1" in sky_cond else 0.0
        q_psf2 = jnp.asarray(sky_cond["psf_q2"], dtype=jnp.float32) if "psf_q2" in sky_cond else 0.0

        e1 = (
            (1.0 + sr.m) * g1
            + sr.c1
            + sr.alpha_psf * psf_e1
            + self.beta_psf * dg_psf1
            + self.eta_psf * q_psf1
            + sr.shape_noise_sigma * z_e[:, 0]
        )
        e2 = (
            (1.0 + sr.m) * g2
            + sr.c2
            + sr.alpha_psf * psf_e2
            + self.beta_psf * dg_psf2
            + self.eta_psf * q_psf2
            + sr.shape_noise_sigma * z_e[:, 1]
        )

        return TransferOutput(
            p_det=p_det,
            detected=detected,
            weight=weight,
            flux=flux_obs,
            flux_err=flux_err,
            e1=e1,
            e2=e2,
            hlr_obs=hlr_obs,
            snr=snr,
            spin2=self.spin2,
            ellipticity_type=self.ellipticity_type,
            bands=self.bands,
            detection_mode=detection_mode,
        )

    def save(self, path: str | Path) -> None:
        """Serialize model weights and convention metadata to plain JSON (pickle-free)."""
        sr = self.shear_response
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_kind": "joint_transfer_emulator",
            "spin2": self.spin2.value,
            "ellipticity_type": self.ellipticity_type.value,
            "bands": list(self.bands),
            "detection_bands": list(self.detection_bands),
            "local_blend_mode": self.local_blend_mode.value,
            "flux_err_floor": float(self.flux_err_floor),
            "flux_err_rel": float(self.flux_err_rel),
            "psf_hlr_default": float(self.psf_hlr_default),
            "beta_psf": float(self.beta_psf),
            "eta_psf": float(self.eta_psf),
            "cond_mean": np.asarray(self.cond_mean).tolist(),
            "cond_std": np.asarray(self.cond_std).tolist(),
            "obs_mean": np.asarray(self.obs_mean).tolist(),
            "obs_std": np.asarray(self.obs_std).tolist(),
            "pdet_params": [
                {"w": np.asarray(l["w"]).tolist(), "b": np.asarray(l["b"]).tolist()}
                for l in self.pdet_params
            ],
            "flow_params": [
                [
                    {"w": np.asarray(n["w"]).tolist(), "b": np.asarray(n["b"]).tolist()}
                    for n in net
                ]
                for net in self.flow_params
            ],
            "shear_response": {
                "m": jnp.asarray(sr.m).tolist(),
                "c1": jnp.asarray(sr.c1).tolist(),
                "c2": jnp.asarray(sr.c2).tolist(),
                "alpha_psf": jnp.asarray(sr.alpha_psf).tolist(),
                "shape_noise_sigma": jnp.asarray(sr.shape_noise_sigma).tolist(),
                "c_sample": None if sr.c_sample is None else jnp.asarray(sr.c_sample).tolist(),
                "n_gamma": None if sr.n_gamma is None else jnp.asarray(sr.n_gamma).tolist(),
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> JointTransferEmulator:
        """Load from JSON, validating convention metadata."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("model_kind") != "joint_transfer_emulator":
            raise ValueError(
                f"Expected model_kind='joint_transfer_emulator', got {payload.get('model_kind')!r}"
            )
        spin2 = Spin2Convention(payload["spin2"])
        ellipticity_type = EllipticityType(payload["ellipticity_type"])
        local_blend_mode = LocalBlendMode(payload["local_blend_mode"])
        sr_raw = payload["shear_response"]
        sr = ShearResponseParams(
            m=jnp.asarray(sr_raw["m"], dtype=jnp.float32),
            c1=jnp.asarray(sr_raw["c1"], dtype=jnp.float32),
            c2=jnp.asarray(sr_raw["c2"], dtype=jnp.float32),
            alpha_psf=jnp.asarray(sr_raw["alpha_psf"], dtype=jnp.float32),
            shape_noise_sigma=jnp.asarray(sr_raw["shape_noise_sigma"], dtype=jnp.float32),
            spin2=spin2,
            c_sample=(
                None
                if sr_raw.get("c_sample") is None
                else jnp.asarray(sr_raw["c_sample"], dtype=jnp.float32)
            ),
            n_gamma=(
                None
                if sr_raw.get("n_gamma") is None
                else jnp.asarray(sr_raw["n_gamma"], dtype=jnp.float32)
            ),
        )
        pdet_params = [
            {
                "w": jnp.asarray(l["w"], dtype=jnp.float32),
                "b": jnp.asarray(l["b"], dtype=jnp.float32),
            }
            for l in payload["pdet_params"]
        ]
        flow_params = [
            [
                {
                    "w": jnp.asarray(n["w"], dtype=jnp.float32),
                    "b": jnp.asarray(n["b"], dtype=jnp.float32),
                }
                for n in net
            ]
            for net in payload["flow_params"]
        ]
        return cls(
            spin2=spin2,
            ellipticity_type=ellipticity_type,
            bands=tuple(payload["bands"]),
            detection_bands=tuple(payload.get("detection_bands", [])),
            local_blend_mode=local_blend_mode,
            shear_response=sr,
            cond_mean=jnp.asarray(payload["cond_mean"], dtype=jnp.float32),
            cond_std=jnp.asarray(payload["cond_std"], dtype=jnp.float32),
            obs_mean=jnp.asarray(payload["obs_mean"], dtype=jnp.float32),
            obs_std=jnp.asarray(payload["obs_std"], dtype=jnp.float32),
            pdet_params=pdet_params,
            flow_params=flow_params,
            flux_err_floor=float(payload["flux_err_floor"]),
            flux_err_rel=float(payload["flux_err_rel"]),
            psf_hlr_default=float(payload["psf_hlr_default"]),
            beta_psf=float(payload.get("beta_psf", 0.0)),
            eta_psf=float(payload.get("eta_psf", 0.0)),
        )


def fit_transfer_emulator(
    truth: Mapping[str, jax.Array | np.ndarray],
    sky_cond: Mapping[str, jax.Array | np.ndarray],
    detected: jax.Array | np.ndarray,
    obs_flux: jax.Array | np.ndarray,
    obs_flux_err: jax.Array | np.ndarray,
    obs_hlr: jax.Array | np.ndarray,
    *,
    bands: tuple[str, ...],
    detection_bands: tuple[str, ...] | None = None,
    shear_response: ShearResponseParams,
    local_blend: LocalBlendFeatures | None = None,
    local_blend_mode: LocalBlendMode = LocalBlendMode.KDTREE_5ARCSEC,
    spin2: Spin2Convention = Spin2Convention.IAU,
    ellipticity_type: EllipticityType = EllipticityType.SHEAR,
    key: jax.Array,
    pdet_steps: int = 400,
    flow_steps: int = 500,
    batch_size: int = 512,
    lr: float = 3e-3,
    hidden: int = 32,
    flow_layers: int = 4,
    flux_err_floor: float = 0.25,
    flux_err_rel: float = 0.05,
    psf_hlr_default: float = 0.35,
    beta_psf: float = 0.0,
    eta_psf: float = 0.0,
) -> tuple[JointTransferEmulator, dict[str, list[float]]]:
    """Fit a `JointTransferEmulator` on matched injection outputs.

    Returns `(emulator, history)` where `history` contains `"pdet_bce"` and
    `"flow_nll"` loss curves.
    """
    det_bands = bands if detection_bands is None else detection_bands
    cond_raw, flux_true, psf_hlr = _build_conditioning_matrix(
        truth, sky_cond, bands, local_blend, psf_hlr_default=psf_hlr_default
    )
    cond_mean = jnp.mean(cond_raw, axis=0)
    cond_std = jnp.maximum(jnp.std(cond_raw, axis=0), 1e-3)
    cond_norm = (cond_raw - cond_mean) / cond_std

    det_arr = jnp.asarray(detected, dtype=jnp.float32)
    n_obj, cond_dim = cond_norm.shape
    n_bands = len(bands)

    # 1. Fit P_det MLP via binary cross-entropy
    k_pdet, k_flow, k_train = jax.random.split(key, 3)
    pdet_params = _init_mlp(k_pdet, [cond_dim, hidden, hidden, 1])
    opt_pdet = optax.adam(lr)
    opt_pdet_state = opt_pdet.init(pdet_params)

    @jax.jit
    def _pdet_step(params, state, x_b, y_b):
        def loss_fn(p):
            logits = _apply_mlp(p, x_b)[..., 0]
            bce = optax.sigmoid_binary_cross_entropy(logits, y_b)
            return jnp.mean(bce)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_state = opt_pdet.update(grads, state, params)
        return optax.apply_updates(params, updates), new_state, loss

    pdet_hist: list[float] = []
    bs_pdet = min(batch_size, n_obj)
    k_loop = k_train
    for _ in range(pdet_steps):
        k_loop, k_sub = jax.random.split(k_loop)
        idx = jax.random.randint(k_sub, (bs_pdet,), 0, n_obj)
        pdet_params, opt_pdet_state, loss_val = _pdet_step(
            pdet_params, opt_pdet_state, cond_norm[idx], det_arr[idx]
        )
        pdet_hist.append(float(loss_val))

    # 2. Fit conditional normalizing flow on detected objects
    det_mask = np.asarray(det_arr) > 0.5
    if int(np.sum(det_mask)) < 8:
        raise ValueError("Need at least 8 detected objects to fit the conditional flow.")

    flux_det = flux_true[det_mask]
    cond_det = cond_norm[det_mask]
    psf_hlr_det = psf_hlr[det_mask]
    hlr_raw = jnp.asarray(truth["hlr"], dtype=jnp.float32)[det_mask]
    hlr_clean = jnp.where(jnp.isfinite(hlr_raw) & (hlr_raw > 0.0), hlr_raw, 0.0)
    hlr_nom = jnp.sqrt(hlr_clean**2 + psf_hlr_det**2)

    obs_f = jnp.asarray(obs_flux, dtype=jnp.float32)
    if obs_f.ndim == 1:
        obs_f = obs_f[:, None]
    obs_fe = jnp.asarray(obs_flux_err, dtype=jnp.float32)
    if obs_fe.ndim == 1:
        obs_fe = obs_fe[:, None]
    obs_h = jnp.asarray(obs_hlr, dtype=jnp.float32)

    obs_f = obs_f[det_mask]
    obs_fe = obs_fe[det_mask]
    obs_h = obs_h[det_mask]

    nom_err = jnp.sqrt(flux_err_floor**2 + (flux_err_rel * jnp.maximum(flux_det, 0.0)) ** 2)
    u_flux = (obs_f - flux_det) / nom_err
    log_err_ratio = jnp.log(jnp.maximum(obs_fe, 1e-6) / nom_err)
    log_hlr_ratio = jnp.log(jnp.maximum(obs_h, 1e-4) / jnp.maximum(hlr_nom, 1e-4))[:, None]

    y_raw = jnp.concatenate([u_flux, log_err_ratio, log_hlr_ratio], axis=-1)
    obs_mean = jnp.mean(y_raw, axis=0)
    obs_std = jnp.maximum(jnp.std(y_raw, axis=0), 1e-3)
    y_norm = (y_raw - obs_mean) / obs_std

    n_det, obs_dim = y_norm.shape
    flow_params = _init_coupling_flow(
        k_flow, dim=obs_dim, cond_dim=cond_dim, n_layers=flow_layers, hidden=hidden
    )
    opt_flow = optax.adam(lr)
    opt_flow_state = opt_flow.init(flow_params)

    @jax.jit
    def _flow_step(params, state, y_b, c_b):
        def nll_fn(p):
            z, log_det = _flow_forward(p, y_b, c_b)
            log_pz = -0.5 * jnp.sum(z * z + math.log(2.0 * math.pi), axis=-1)
            return -jnp.mean(log_pz + log_det)

        loss, grads = jax.value_and_grad(nll_fn)(params)
        updates, new_state = opt_flow.update(grads, state, params)
        return optax.apply_updates(params, updates), new_state, loss

    flow_hist: list[float] = []
    bs_flow = min(batch_size, n_det)
    for _ in range(flow_steps):
        k_loop, k_sub = jax.random.split(k_loop)
        idx = jax.random.randint(k_sub, (bs_flow,), 0, n_det)
        flow_params, opt_flow_state, loss_val = _flow_step(
            flow_params, opt_flow_state, y_norm[idx], cond_det[idx]
        )
        flow_hist.append(float(loss_val))

    emulator = JointTransferEmulator(
        spin2=spin2,
        ellipticity_type=ellipticity_type,
        bands=bands,
        detection_bands=det_bands,
        local_blend_mode=local_blend_mode,
        shear_response=shear_response,
        cond_mean=cond_mean,
        cond_std=cond_std,
        obs_mean=obs_mean,
        obs_std=obs_std,
        pdet_params=pdet_params,
        flow_params=flow_params,
        flux_err_floor=flux_err_floor,
        flux_err_rel=flux_err_rel,
        psf_hlr_default=psf_hlr_default,
        beta_psf=beta_psf,
        eta_psf=eta_psf,
    )
    return emulator, {"pdet_bce": pdet_hist, "flow_nll": flow_hist}
