"""Transfer-function contract: joint emulator interface with a pure-JAX parametric baseline.

Both the full non-Gaussian joint emulator (calibrated local-blending `P_det` +
conditional normalizing flow + explicit spin-2 shear layer) and the Slice-1
parametric baseline implement the same `TransferFunction` protocol and serialize
without pickle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from .truth import EllipticityType, SCHEMA_VERSION, Spin2Convention


class DetectionMode(StrEnum):
    """How `TransferFunction.apply` converts calibrated `P_det` into selection."""

    BERNOULLI = "bernoulli"
    EXPECTED_WEIGHT = "expected_weight"


class LocalBlendMode(StrEnum):
    """Local crowding/blending conditioning strategy for `P_det` and observable flows."""

    NONE = "none"
    KDTREE_5ARCSEC = "kdtree_5arcsec"
    HYBRID_1BAND = "hybrid_1band"


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LocalBlendFeatures:
    """Per-object local crowding features extracted from `TruthCatalog`."""

    neighbor_sb: jax.Array
    d1_arcsec: jax.Array
    flux_ratio_1: jax.Array
    d2_arcsec: jax.Array
    flux_ratio_2: jax.Array
    is_forced_band: jax.Array | None = None

    def tree_flatten(self):
        children = (
            self.neighbor_sb,
            self.d1_arcsec,
            self.flux_ratio_1,
            self.d2_arcsec,
            self.flux_ratio_2,
            self.is_forced_band,
        )
        return children, ()

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ShearResponseParams:
    """Explicit auditable spin-2 shear and magnification response layer."""

    m: jax.Array
    c1: jax.Array
    c2: jax.Array
    alpha_psf: jax.Array
    shape_noise_sigma: jax.Array
    spin2: Spin2Convention
    c_sample: jax.Array | None = None
    n_gamma: jax.Array | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")

    def tree_flatten(self):
        children = (
            self.m,
            self.c1,
            self.c2,
            self.alpha_psf,
            self.shape_noise_sigma,
            self.c_sample,
            self.n_gamma,
        )
        return children, (self.spin2,)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (spin2,) = aux_data
        m, c1, c2, alpha_psf, shape_noise_sigma, c_sample, n_gamma = children
        return cls(
            m=m,
            c1=c1,
            c2=c2,
            alpha_psf=alpha_psf,
            shape_noise_sigma=shape_noise_sigma,
            spin2=spin2,
            c_sample=c_sample,
            n_gamma=n_gamma,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TransferOutput:
    """Differentiable JAX output returned by `TransferFunction.apply`."""

    p_det: jax.Array
    detected: jax.Array | None
    weight: jax.Array
    flux: jax.Array
    flux_err: jax.Array
    e1: jax.Array
    e2: jax.Array
    hlr_obs: jax.Array
    snr: jax.Array
    spin2: Spin2Convention
    ellipticity_type: EllipticityType
    bands: tuple[str, ...]
    detection_mode: DetectionMode

    def tree_flatten(self):
        children = (
            self.p_det,
            self.detected,
            self.weight,
            self.flux,
            self.flux_err,
            self.e1,
            self.e2,
            self.hlr_obs,
            self.snr,
        )
        aux = (self.spin2, self.ellipticity_type, self.bands, self.detection_mode)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        spin2, ellipticity_type, bands, detection_mode = aux_data
        return cls(
            *children,
            spin2=spin2,
            ellipticity_type=ellipticity_type,
            bands=bands,
            detection_mode=detection_mode,
        )


@runtime_checkable
class TransferFunction(Protocol):
    """Joint transfer-function protocol shared by neural flows and parametric baselines."""

    spin2: Spin2Convention
    ellipticity_type: EllipticityType
    bands: tuple[str, ...]
    detection_bands: tuple[str, ...]
    local_blend_mode: LocalBlendMode
    shear_response: ShearResponseParams

    def detection_prob(
        self,
        truth: Mapping[str, jax.Array],
        sky_cond: Mapping[str, jax.Array],
        local_blend: LocalBlendFeatures | None = None,
    ) -> jax.Array: ...

    def apply(
        self,
        truth: Mapping[str, jax.Array],
        sky_cond: Mapping[str, jax.Array],
        *,
        key: jax.Array | None = None,
        local_blend: LocalBlendFeatures | None = None,
        detection_mode: DetectionMode = DetectionMode.EXPECTED_WEIGHT,
    ) -> TransferOutput: ...

    def save(self, path: str | Path) -> None: ...


@dataclass(frozen=True)
class ParametricTransferBaseline:
    """Minimal pure-JAX parametric baseline implementing `TransferFunction`.

    Combines a logistic calibrated `P_det`, heteroscedastic Gaussian photometry,
    quadrature PSF-broadened `hlr_obs`, and an explicit `ShearResponseParams`
    spin-2 layer. Differentiable in `DetectionMode.EXPECTED_WEIGHT` and serialized
    to plain JSON (no pickle).
    """

    spin2: Spin2Convention
    ellipticity_type: EllipticityType
    bands: tuple[str, ...]
    detection_bands: tuple[str, ...]
    shear_response: ShearResponseParams
    local_blend_mode: LocalBlendMode = LocalBlendMode.NONE
    pdet_snr_pivot: float = 8.0
    pdet_snr_slope: float = 4.0
    pdet_blend_slope: float = 0.0
    flux_bias: float = 0.0
    flux_err_floor: float = 0.25
    flux_err_rel: float = 0.05
    psf_hlr_default: float = 0.35

    def __post_init__(self) -> None:
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")
        if not isinstance(self.ellipticity_type, EllipticityType):
            raise ValueError(
                f"ellipticity_type must be an EllipticityType, got {self.ellipticity_type!r}"
            )
        if not isinstance(self.local_blend_mode, LocalBlendMode):
            raise ValueError(
                f"local_blend_mode must be a LocalBlendMode, got {self.local_blend_mode!r}"
            )
        if not self.bands or len(set(self.bands)) != len(self.bands):
            raise ValueError(f"bands must be a non-empty tuple of unique strings, got {self.bands!r}")
        if not set(self.detection_bands).issubset(self.bands):
            raise ValueError(
                f"detection_bands {self.detection_bands!r} must be a subset of bands {self.bands!r}"
            )
        if self.shear_response.spin2 is not self.spin2:
            raise ValueError(
                f"shear_response.spin2 ({self.shear_response.spin2}) != spin2 ({self.spin2})"
            )

    def _flux_matrix(self, truth: Mapping[str, jax.Array]) -> jax.Array:
        return jnp.stack([jnp.asarray(truth[f"flux_{b}"]) for b in self.bands], axis=-1)

    def _flux_err_and_snr(
        self, flux_true: jax.Array, sky_cond: Mapping[str, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        del sky_cond
        pos_flux = jnp.maximum(flux_true, 0.0)
        flux_err = jnp.sqrt(self.flux_err_floor**2 + (self.flux_err_rel * pos_flux) ** 2)
        det_idx = [
            self.bands.index(b) for b in (self.detection_bands or self.bands) if b in self.bands
        ]
        det_snr_sq = jnp.sum((pos_flux[:, det_idx] / flux_err[:, det_idx]) ** 2, axis=-1)
        snr = jnp.sqrt(jnp.maximum(det_snr_sq, 1e-12))
        return flux_err, snr

    def detection_prob(
        self,
        truth: Mapping[str, jax.Array],
        sky_cond: Mapping[str, jax.Array],
        local_blend: LocalBlendFeatures | None = None,
    ) -> jax.Array:
        """Evaluate calibrated logistic detection probability `P_det` in `(0, 1)`."""
        flux_true = self._flux_matrix(truth)
        _, snr = self._flux_err_and_snr(flux_true, sky_cond)
        logit = self.pdet_snr_slope * (jnp.log10(snr) - jnp.log10(self.pdet_snr_pivot))
        if local_blend is not None:
            logit = logit - self.pdet_blend_slope * jnp.asarray(local_blend.neighbor_sb)
        return jax.nn.sigmoid(logit)

    def apply(
        self,
        truth: Mapping[str, jax.Array],
        sky_cond: Mapping[str, jax.Array],
        *,
        key: jax.Array | None = None,
        local_blend: LocalBlendFeatures | None = None,
        detection_mode: DetectionMode = DetectionMode.EXPECTED_WEIGHT,
    ) -> TransferOutput:
        """Apply the parametric baseline to projected `TruthCatalog` JAX arrays."""
        if not isinstance(detection_mode, DetectionMode):
            raise ValueError(
                f"detection_mode must be a DetectionMode, got {detection_mode!r}"
            )
        if detection_mode is DetectionMode.BERNOULLI and key is None:
            raise ValueError("A JAX PRNG `key` is required when detection_mode='bernoulli'.")

        flux_true = self._flux_matrix(truth)
        flux_err, snr = self._flux_err_and_snr(flux_true, sky_cond)
        p_det = self.detection_prob(truth, sky_cond, local_blend=local_blend)

        n_obj = flux_true.shape[0]
        base_weight = (
            jnp.asarray(truth["weight"]) if "weight" in truth else jnp.ones((n_obj,), dtype=flux_true.dtype)
        )

        if key is not None:
            k_det, k_flux, k_e = jax.random.split(key, 3)
            z_flux = jax.random.normal(k_flux, shape=flux_true.shape, dtype=flux_true.dtype)
            z_e = jax.random.normal(k_e, shape=(n_obj, 2), dtype=flux_true.dtype)
        else:
            k_det = None
            z_flux = jnp.zeros_like(flux_true)
            z_e = jnp.zeros((n_obj, 2), dtype=flux_true.dtype)

        if detection_mode is DetectionMode.BERNOULLI:
            assert k_det is not None
            detected = jax.random.bernoulli(k_det, p_det)
            weight = base_weight * detected.astype(base_weight.dtype)
        else:
            detected = None
            weight = base_weight * p_det

        flux_obs = flux_true * (1.0 + self.flux_bias) + flux_err * z_flux

        hlr_raw = jnp.asarray(truth["hlr"])
        hlr_clean = jnp.where(jnp.isfinite(hlr_raw), hlr_raw, 0.0)
        psf_hlr = (
            jnp.asarray(sky_cond["seeing_fwhm"]) / 2.0
            if "seeing_fwhm" in sky_cond
            else jnp.asarray(self.psf_hlr_default, dtype=hlr_clean.dtype)
        )
        hlr_obs = jnp.sqrt(hlr_clean**2 + psf_hlr**2)

        sr = self.shear_response
        gamma1 = jnp.asarray(truth["gamma1"])
        gamma2 = jnp.asarray(truth["gamma2"])
        if "kappa" in truth:
            inv_one_minus_k = 1.0 / (1.0 - jnp.asarray(truth["kappa"]))
            g1 = gamma1 * inv_one_minus_k
            g2 = gamma2 * inv_one_minus_k
        else:
            g1 = gamma1
            g2 = gamma2
        psf_e1 = jnp.asarray(sky_cond["psf_e1"]) if "psf_e1" in sky_cond else 0.0
        psf_e2 = jnp.asarray(sky_cond["psf_e2"]) if "psf_e2" in sky_cond else 0.0
        e1 = (1.0 + sr.m) * g1 + sr.c1 + sr.alpha_psf * psf_e1 + sr.shape_noise_sigma * z_e[:, 0]
        e2 = (1.0 + sr.m) * g2 + sr.c2 + sr.alpha_psf * psf_e2 + sr.shape_noise_sigma * z_e[:, 1]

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
        """Serialize parameters and convention metadata to plain JSON (pickle-free)."""
        sr = self.shear_response
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_kind": "parametric_baseline",
            "spin2": self.spin2.value,
            "ellipticity_type": self.ellipticity_type.value,
            "bands": list(self.bands),
            "detection_bands": list(self.detection_bands),
            "local_blend_mode": self.local_blend_mode.value,
            "pdet_snr_pivot": float(self.pdet_snr_pivot),
            "pdet_snr_slope": float(self.pdet_snr_slope),
            "pdet_blend_slope": float(self.pdet_blend_slope),
            "flux_bias": float(self.flux_bias),
            "flux_err_floor": float(self.flux_err_floor),
            "flux_err_rel": float(self.flux_err_rel),
            "psf_hlr_default": float(self.psf_hlr_default),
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
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ParametricTransferBaseline:
        """Load from JSON, refusing files with missing or invalid convention metadata."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Transfer function JSON must be an object.")
        if payload.get("model_kind") != "parametric_baseline":
            raise ValueError(
                f"Expected model_kind='parametric_baseline', got {payload.get('model_kind')!r}."
            )
        required = ("spin2", "ellipticity_type", "bands", "local_blend_mode", "shear_response")
        missing = [k for k in required if k not in payload]
        if missing:
            raise ValueError(f"Missing required transfer-function metadata keys: {missing}")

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
        return cls(
            spin2=spin2,
            ellipticity_type=ellipticity_type,
            bands=tuple(payload["bands"]),
            detection_bands=tuple(payload.get("detection_bands", [])),
            shear_response=sr,
            local_blend_mode=local_blend_mode,
            pdet_snr_pivot=float(payload["pdet_snr_pivot"]),
            pdet_snr_slope=float(payload["pdet_snr_slope"]),
            pdet_blend_slope=float(payload["pdet_blend_slope"]),
            flux_bias=float(payload["flux_bias"]),
            flux_err_floor=float(payload["flux_err_floor"]),
            flux_err_rel=float(payload["flux_err_rel"]),
            psf_hlr_default=float(payload["psf_hlr_default"]),
        )
