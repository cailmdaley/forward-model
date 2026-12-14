"""Narrow `genshear` Stein-response shear adapter and PSF-matched detection helper.

Provides:
- `GenshearConfig`, `run_genshear`, and `genshear_estimate_to_measured_catalog`: wraps
  `genshear.measure` (joint MAP elliptical-Gaussian fit or weighted moments with exact
  Stein shear/selection/detection response `R = de/dg`) and converts its `ShearEstimate`
  into a validated `narcissus.contracts.MeasuredCatalog` carrying `r11`, `r22`, `r12`,
  `r21`, `weight`, and `flags`.
- `psf_matched_detect`: self-contained NumPy/SciPy PSF-matched linear filter S/N map and
  local-maximum peak extractor for quick single-band detection checks.

Not differentiable: external estimator adapter and discrete peak finder.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MeasuredCatalog,
    Reddening,
    Spin2Convention,
)

__all__ = [
    "GenshearConfig",
    "genshear_estimate_to_measured_catalog",
    "psf_matched_detect",
    "run_genshear",
]


@dataclass(frozen=True)
class GenshearConfig:
    """Configuration for a `genshear` multi-epoch Stein-response measurement run."""

    estimator: str = "gaussfit"
    gamma_scale: float = 1.25
    symmetrise: bool = True
    weight_floor: float = 0.01
    gn_steps: int = 8
    damping: float = 0.1
    gn_init: str = "prior"
    gain: float | None = None
    mask_radius: float | None = None
    band: str = "cfis_megacam_r"
    detection_bands: tuple[str, ...] | None = None
    spin2: Spin2Convention = Spin2Convention.IAU
    reddening: Reddening = Reddening.EXTINCTED
    adapter_version: str = "genshear-v1"
    seed_manifest: Mapping[str, int] | None = None


def genshear_estimate_to_measured_catalog(
    estimate: Any,
    *,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    band: str = "cfis_megacam_r",
    detection_bands: tuple[str, ...] | None = None,
    fluxes_nmgy: np.ndarray | None = None,
    flux_errs_nmgy: np.ndarray | None = None,
    hlr_obs: np.ndarray | None = None,
    spin2: Spin2Convention = Spin2Convention.IAU,
    reddening: Reddening = Reddening.EXTINCTED,
    adapter_version: str = "genshear-v1",
    seed_manifest: Mapping[str, int] | None = None,
) -> MeasuredCatalog:
    """Convert a `genshear.ShearEstimate` (or compatible mapping) into `MeasuredCatalog`.

    Reads `e` `(N, 2)`, `R` or `Rw` `(N, 2, 2)`, optional `w` `(N,)`, `flags` `(N,)`, and
    `extra["lnsnr"]` `(N,)` to populate `MeasuredCatalog` with `r11`, `r22`, and extra
    off-diagonal response columns `r12`, `r21`.
    """
    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    n = ra.shape[0]

    e = np.asarray(_get(estimate, "e"), dtype=np.float64)
    if e.shape != (n, 2):
        raise ValueError(f"Expected e shape ({n}, 2), got {e.shape}")

    resp_raw = _get(estimate, "Rw", None)
    if resp_raw is None:
        resp_raw = _get(estimate, "R")
    resp = np.asarray(resp_raw, dtype=np.float64)
    if resp.shape != (n, 2, 2):
        raise ValueError(f"Expected response matrix shape ({n}, 2, 2), got {resp.shape}")

    weights = _get(estimate, "w", None)
    w_arr = np.ones(n, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    flags_raw = _get(estimate, "flags", None)
    flags = np.zeros(n, dtype=np.int32) if flags_raw is None else np.asarray(flags_raw, dtype=np.int32)

    extra = _get(estimate, "extra", {}) or {}
    if isinstance(extra, Mapping) and "lnsnr" in extra:
        snr = np.exp(np.asarray(extra["lnsnr"], dtype=np.float64)).astype(np.float32)
    else:
        snr = np.full(n, np.nan, dtype=np.float32)

    flux = np.full(n, np.nan, dtype=np.float32) if fluxes_nmgy is None else np.asarray(fluxes_nmgy, dtype=np.float32)
    flux_err = (
        np.full(n, np.nan, dtype=np.float32)
        if flux_errs_nmgy is None
        else np.asarray(flux_errs_nmgy, dtype=np.float32)
    )
    hlr = np.full(n, np.nan, dtype=np.float32) if hlr_obs is None else np.asarray(hlr_obs, dtype=np.float32)

    det_bands = (band,) if detection_bands is None else tuple(detection_bands)
    meta = CatalogMetadata(
        spin2=spin2,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=reddening,
        bands=(band,),
        detection_bands=det_bands,
        adapter_version=adapter_version,
        seed_manifest=seed_manifest,
    )
    return MeasuredCatalog.from_arrays(
        {
            "meas_id": np.arange(n, dtype=np.int64),
            "ra": ra,
            "dec": dec,
            "e1": e[:, 0].astype(np.float32),
            "e2": e[:, 1].astype(np.float32),
            "weight": w_arr,
            "hlr_obs": hlr,
            "snr": snr,
            "flags": flags,
            "r11": resp[:, 0, 0].astype(np.float32),
            "r22": resp[:, 1, 1].astype(np.float32),
            "r12": resp[:, 0, 1].astype(np.float32),
            "r21": resp[:, 1, 0].astype(np.float32),
            f"flux_{band}": flux,
            f"flux_err_{band}": flux_err,
        },
        meta,
    )


def run_genshear(
    batch: Any,
    *,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    config: GenshearConfig = GenshearConfig(),
    fluxes_nmgy: np.ndarray | None = None,
    flux_errs_nmgy: np.ndarray | None = None,
    hlr_obs: np.ndarray | None = None,
) -> MeasuredCatalog:
    """Invoke `genshear.api.measure(batch, gs_config)` and convert output to `MeasuredCatalog`."""
    from genshear.api import Config as GsConfig
    from genshear.api import measure as gs_measure

    gs_cfg = GsConfig(
        estimator=config.estimator,
        gamma_scale=config.gamma_scale,
        symmetrise=config.symmetrise,
        weight_floor=config.weight_floor,
        gn_steps=config.gn_steps,
        damping=config.damping,
        gn_init=config.gn_init,
        gain=config.gain,
        mask_radius=config.mask_radius,
    )
    estimate = gs_measure(batch, gs_cfg)
    return genshear_estimate_to_measured_catalog(
        estimate,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        band=config.band,
        detection_bands=config.detection_bands,
        fluxes_nmgy=fluxes_nmgy,
        flux_errs_nmgy=flux_errs_nmgy,
        hlr_obs=hlr_obs,
        spin2=config.spin2,
        reddening=config.reddening,
        adapter_version=config.adapter_version,
        seed_manifest=config.seed_manifest,
    )


def psf_matched_detect(
    image: np.ndarray,
    psf_kernel: np.ndarray,
    noise_var: float | np.ndarray,
    *,
    threshold_sigma: float = 5.0,
    min_sep_px: int = 3,
    edge_margin_px: int = 2,
) -> dict[str, np.ndarray]:
    """Run optimal PSF-matched linear filter detection on a 2D background-subtracted image.

    Computes the matched-filter signal-to-noise map:
    $$\\mathrm{S/N}(x, y) = \\frac{(I \\star P)(x, y)}{\\sqrt{(V \\star P^2)(x, y)}}$$
    where $P$ is the unit-sum PSF kernel, $\\star$ denotes cross-correlation, and $V$ is the
    pixel variance map, then extracts local maxima above `threshold_sigma`.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys `x`, `y` (0-based pixel coordinates), `snr`, `flux` (optimal
        point-source flux estimate), `flux_err`, and `snr_map` (2D float64 array).
    """
    img = np.asarray(image, dtype=np.float64)
    psf = np.asarray(psf_kernel, dtype=np.float64)
    if img.ndim != 2 or psf.ndim != 2:
        raise ValueError("image and psf_kernel must both be 2D arrays.")
    psf_sum = float(psf.sum())
    if psf_sum == 0.0:
        raise ValueError("psf_kernel must have non-zero sum.")
    psf_norm = psf / psf_sum
    # Cross-correlation = convolution with reversed kernel.
    k_rev = psf_norm[::-1, ::-1]
    k2_rev = k_rev * k_rev

    var_map = (
        np.full_like(img, float(noise_var), dtype=np.float64)
        if np.ndim(noise_var) == 0
        else np.asarray(noise_var, dtype=np.float64)
    )
    if var_map.shape != img.shape:
        raise ValueError(f"noise_var shape {var_map.shape} != image shape {img.shape}")

    num = fftconvolve(img, k_rev, mode="same")
    den_var = np.maximum(fftconvolve(var_map, k2_rev, mode="same"), 1e-30)
    snr_map = num / np.sqrt(den_var)

    # Optimal point-source flux estimate and uncertainty for unit-sum PSF:
    # F_hat = (I * P) / sum(P^2), Var(F_hat) = (V * P^2) / (sum(P^2))^2.
    p2_sum = float(np.sum(psf_norm * psf_norm))
    flux_map = num / p2_sum
    flux_err_map = np.sqrt(den_var) / p2_sum

    size = 2 * int(min_sep_px) + 1
    local_max = (snr_map == maximum_filter(snr_map, size=size, mode="constant", cval=-np.inf))
    mask = local_max & (snr_map >= float(threshold_sigma))
    if edge_margin_px > 0:
        m = int(edge_margin_px)
        mask[:m, :] = False
        mask[-m:, :] = False
        mask[:, :m] = False
        mask[:, -m:] = False

    yy, xx = np.nonzero(mask)
    order = np.argsort(-snr_map[yy, xx])
    yy, xx = yy[order], xx[order]
    return {
        "x": xx.astype(np.float64),
        "y": yy.astype(np.float64),
        "snr": snr_map[yy, xx].astype(np.float64),
        "flux": flux_map[yy, xx].astype(np.float64),
        "flux_err": flux_err_map[yy, xx].astype(np.float64),
        "snr_map": snr_map,
    }
