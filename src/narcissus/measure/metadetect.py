"""Narrow `metadetect` and `pizza-cutter` measurement adapter returning `MeasuredCatalog`.

Wraps single-cell or tile-level `metadetect` execution (following DES Y6 `metadetect-v10` /
UNIONS cell-coadd conventions) and converts per-shear-step structured outputs into a
validated `narcissus.contracts.MeasuredCatalog` with `mdet_step`, `ra_noshear`,
`dec_noshear`, `mfrac`, nanomaggy fluxes, and `float64` ICRS coordinates.

Also provides `patch_piff_header_wcs_loader` so `des-pizza-cutter` can load Piff PSF models
fitted against standard image-header TPV WCS rather than requiring `pixmappy`.

Not differentiable: external measurement pipeline adapter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
import os
from typing import Any

import numpy as np

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MeasuredCatalog,
    Reddening,
    Spin2Convention,
)


class MdetStep(StrEnum):
    """Metadetect shear step label."""

    NOSHEAR = "noshear"
    STEP_1P = "1p"
    STEP_1M = "1m"
    STEP_2P = "2p"
    STEP_2M = "2m"

__all__ = [
    "MdetStep",
    "MetadetectConfig",
    "build_metadetect_config",
    "capped_recon_psf",
    "make_ngmix_mbobs",
    "metadetect_results_to_measured_catalog",
    "patch_piff_header_wcs_loader",
    "run_metadetect_cell",
]

DEFAULT_MDET_FITTERS: tuple[dict[str, Any], ...] = (
    {"model": "wmom", "weight": {"fwhm": 1.2}, "symmetrize": False},
    {"model": "pgauss", "weight": {"fwhm": 2.0}, "symmetrize": False},
    {"model": "gauss", "weight": {"fwhm": 2.0}, "symmetrize": False, "coadd": False},
)


@dataclass(frozen=True)
class MetadetectConfig:
    """Configuration for a `metadetect` cell measurement run."""

    band: str = "cfis_megacam_r"
    detection_bands: tuple[str, ...] | None = None
    zeropoint: float = 30.0
    metacal_step: float = 0.01
    psf_mode: str = "fitgauss"
    recon_cap: float | None = None
    shear_types: tuple[str, ...] = ("noshear", "1p", "1m", "2p", "2m")
    use_noise_image: bool = True
    fitter: str = "wmom"
    fitters: tuple[Mapping[str, Any], ...] = field(default_factory=lambda: DEFAULT_MDET_FITTERS)
    box_size: int = 64
    mfrac_fwhm: float = 2.0
    bmask_flags: int = 1 << 30
    nodet_flags: int = 0
    spin2: Spin2Convention = Spin2Convention.IAU
    reddening: Reddening = Reddening.EXTINCTED
    adapter_version: str = "metadetect-v10"
    seed_manifest: Mapping[str, int] | None = None


def build_metadetect_config(config: MetadetectConfig) -> dict[str, Any]:
    """Build the dictionary passed to `metadetect.do_metadetect`."""
    return {
        "metacal": {
            "psf": config.psf_mode,
            "types": list(config.shear_types),
            "use_noise_image": bool(config.use_noise_image),
            "step": float(config.metacal_step),
        },
        "fitters": [dict(f) for f in config.fitters],
        "sx": None,
        "nodet_flags": int(config.nodet_flags),
        "bmask_flags": int(config.bmask_flags),
        "mfrac_fwhm": float(config.mfrac_fwhm),
        "meds": {
            "box_padding": 2,
            "box_type": "iso_radius",
            "max_box_size": int(config.box_size),
            "min_box_size": int(config.box_size),
            "rad_fac": 2,
            "rad_min": 4,
            "weight_type": "uberseg",
        },
    }


def capped_recon_psf(psf_obs: Any, rng: np.random.Generator, *, cap: float) -> Any:
    """Build a round Gaussian reconvolution PSF with ellipticity dilation capped at `cap`.

    `ngmix`'s default `fitgauss` caps the major-axis dilation at `1.1`, which binds for
    elongated PSFs (`|e| >= 0.1`). Raising `cap` prevents deconvolving along the major
    axis from amplifying noise.
    """
    import galsim
    from ngmix import moments
    from ngmix.admom import AdmomFitter
    from ngmix.guessers import GMixPSFGuesser
    from ngmix.runners import run_psf_fitter

    res = run_psf_fitter(
        obs=psf_obs,
        fitter=AdmomFitter(rng=rng),
        guesser=GMixPSFGuesser(rng=rng, ngauss=1),
        ntry=4,
    )
    if res["flags"] != 0:
        return "fitgauss"
    (e1, e2), t_val = res["e"], res["T"]
    irr, irc, icc = moments.e2mom(e1, e2, t_val)
    lam_max = float(np.linalg.eigvalsh(np.array([[irr, irc], [irc, icc]])).max())
    dilation = min(1.0 + 2.0 * (np.sqrt(lam_max / (0.5 * t_val)) - 1.0), float(cap))
    return galsim.Gaussian(sigma=np.sqrt(0.5 * t_val * dilation), flux=float(psf_obs.image.sum()))


def make_ngmix_mbobs(
    image: np.ndarray,
    noise: np.ndarray,
    psf_image: np.ndarray,
    *,
    pixel_scale: float,
    noise_sigma: float,
    mfrac: np.ndarray | None = None,
    bmask: np.ndarray | None = None,
) -> Any:
    """Construct a single-band `ngmix.MultiBandObsList` for a cell coadd image."""
    import ngmix

    img = np.asarray(image, dtype=np.float64)
    noi = np.asarray(noise, dtype=np.float64)
    psf = np.asarray(psf_image, dtype=np.float64)
    if img.shape != noi.shape:
        raise ValueError(f"image shape {img.shape} != noise shape {noi.shape}")

    psf_h = 0.5 * (psf.shape[0] - 1)
    psf_w = 0.5 * (psf.shape[1] - 1)
    psf_jac = ngmix.DiagonalJacobian(scale=float(pixel_scale), row=psf_h, col=psf_w)
    psf_sigma = max(1e-3 * float(np.max(np.abs(psf))), 1e-12)
    psf_obs = ngmix.Observation(
        psf,
        weight=np.full(psf.shape, 1.0 / (psf_sigma * psf_sigma), dtype=np.float64),
        jacobian=psf_jac,
    )

    c_row = 0.5 * (img.shape[0] - 1)
    c_col = 0.5 * (img.shape[1] - 1)
    jac = ngmix.DiagonalJacobian(scale=float(pixel_scale), row=c_row, col=c_col)
    bmask_arr = np.zeros(img.shape, dtype=np.int32) if bmask is None else np.asarray(bmask, dtype=np.int32)
    mfrac_arr = np.zeros(img.shape, dtype=np.float64) if mfrac is None else np.asarray(mfrac, dtype=np.float64)

    obs = ngmix.Observation(
        img,
        weight=np.full(img.shape, 1.0 / (float(noise_sigma) ** 2), dtype=np.float64),
        bmask=bmask_arr,
        ormask=bmask_arr.copy(),
        noise=noi,
        jacobian=jac,
        psf=psf_obs,
        mfrac=mfrac_arr,
    )
    obs_list = ngmix.ObsList()
    obs_list.append(obs)
    mbobs = ngmix.MultiBandObsList()
    mbobs.append(obs_list)
    return mbobs


def _flux_adu_to_nanomaggies(flux_adu: np.ndarray, zeropoint: float) -> np.ndarray:
    """Convert ADU flux at AB `zeropoint` to nanomaggies (`ZP = 22.5`)."""
    scale = 10.0 ** (-0.4 * (float(zeropoint) - 22.5))
    return np.asarray(flux_adu, dtype=np.float64) * scale


def metadetect_results_to_measured_catalog(
    results: Mapping[str, np.ndarray],
    *,
    band: str = "cfis_megacam_r",
    detection_bands: Sequence[str] | None = None,
    zeropoint: float = 30.0,
    pixel_scale: float = 0.1857,
    fitter: str = "wmom",
    wcs: Any | None = None,
    ra0_deg: float = 0.0,
    dec0_deg: float = 0.0,
    shape_origin_px: tuple[float, float] = (0.0, 0.0),
    spin2: Spin2Convention = Spin2Convention.IAU,
    reddening: Reddening = Reddening.EXTINCTED,
    adapter_version: str = "metadetect-v10",
    seed_manifest: Mapping[str, int] | None = None,
) -> MeasuredCatalog:
    """Convert raw `metadetect` per-shear-step structured arrays into `MeasuredCatalog`.

    Parameters
    ----------
    results : Mapping[str, np.ndarray]
        Mapping from shear step (`"noshear"`, `"1p"`, `"1m"`, `"2p"`, `"2m"`) to structured
        NumPy arrays returned by `metadetect.do_metadetect`.
    band : str, optional
        Canonical bandpass identifier.
    detection_bands : Sequence[str], optional
        Detection bandpass identifiers (defaults to `(band,)`).
    zeropoint : float, optional
        AB magnitude zeropoint of the input image fluxes.
    pixel_scale : float, optional
        Pixel scale in arcsec/pixel (used when `wcs` is None).
    fitter : str, optional
        Fitter prefix in the structured arrays (`"wmom"`, `"pgauss"`, or `"gauss"`).
    wcs : astropy.wcs.WCS, optional
        Optional celestial WCS mapping `(col, row)` 0-based pixels to `(ra, dec)` degrees.
        When omitted, uses a local tangent-plane projection centered on `(ra0_deg, dec0_deg)`.
    ra0_deg, dec0_deg : float, optional
        Fallback tangent center when `wcs` is None.
    shape_origin_px : tuple[float, float], optional
        `(col0, row0)` pixel origin for the fallback tangent-plane projection.

    Returns
    -------
    MeasuredCatalog
        Validated catalogue with `mdet_step`, `ra_noshear`, `dec_noshear`, `mfrac`, `e1`,
        `e2`, `T`, `psf_e1`, `psf_e2`, `psf_T`, and nanomaggy fluxes.
    """
    valid_steps = {step.value for step in MdetStep}
    chunks: list[dict[str, np.ndarray]] = []
    next_id = 0

    def _pix_to_sky(col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if wcs is not None:
            ra, dec = wcs.all_pix2world(col, row, 0)
            return np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
        dx_deg = (col - float(shape_origin_px[0])) * float(pixel_scale) / 3600.0
        dy_deg = (row - float(shape_origin_px[1])) * float(pixel_scale) / 3600.0
        cos_d = max(float(np.cos(np.deg2rad(dec0_deg))), 1e-6)
        ra = np.mod(float(ra0_deg) - dx_deg / cos_d, 360.0)
        dec = float(dec0_deg) + dy_deg
        return ra.astype(np.float64), dec.astype(np.float64)

    for step_name, arr in results.items():
        if step_name not in valid_steps:
            raise ValueError(f"Unknown metadetect shear step {step_name!r}; expected {sorted(valid_steps)}")
        if arr is None or len(arr) == 0:
            continue
        names = set(arr.dtype.names or ())
        n = len(arr)

        col = np.asarray(arr["sx_col"], dtype=np.float64) if "sx_col" in names else np.zeros(n)
        row = np.asarray(arr["sx_row"], dtype=np.float64) if "sx_row" in names else np.zeros(n)
        col_ns = np.asarray(arr["sx_col_noshear"], dtype=np.float64) if "sx_col_noshear" in names else col
        row_ns = np.asarray(arr["sx_row_noshear"], dtype=np.float64) if "sx_row_noshear" in names else row
        ra, dec = _pix_to_sky(col, row)
        ra_ns, dec_ns = _pix_to_sky(col_ns, row_ns)

        p = f"{fitter}_"
        g_key = f"{p}g"
        if g_key in names:
            g = np.asarray(arr[g_key], dtype=np.float64)
            e1, e2 = g[:, 0], g[:, 1]
        else:
            e1 = np.asarray(arr[f"{p}e1"], dtype=np.float64) if f"{p}e1" in names else np.full(n, np.nan)
            e2 = np.asarray(arr[f"{p}e2"], dtype=np.float64) if f"{p}e2" in names else np.full(n, np.nan)

        t_val = np.asarray(arr[f"{p}T"], dtype=np.float64) if f"{p}T" in names else np.full(n, np.nan)
        hlr_obs = np.sqrt(np.maximum(t_val, 0.0) / 2.0) * np.sqrt(2.0 * np.log(2.0))

        flux_adu = (
            np.asarray(arr[f"{p}band_flux"], dtype=np.float64).reshape(n, -1)[:, 0]
            if f"{p}band_flux" in names
            else np.asarray(arr[f"{p}flux"], dtype=np.float64)
            if f"{p}flux" in names
            else np.full(n, np.nan)
        )
        flux_err_adu = (
            np.asarray(arr[f"{p}band_flux_err"], dtype=np.float64).reshape(n, -1)[:, 0]
            if f"{p}band_flux_err" in names
            else np.asarray(arr[f"{p}flux_err"], dtype=np.float64)
            if f"{p}flux_err" in names
            else np.full(n, np.nan)
        )
        flux_nmgy = _flux_adu_to_nanomaggies(flux_adu, zeropoint)
        flux_err_nmgy = _flux_adu_to_nanomaggies(flux_err_adu, zeropoint)

        if f"{p}s2n" in names:
            snr = np.asarray(arr[f"{p}s2n"], dtype=np.float64)
        else:
            snr = np.where(flux_err_nmgy > 0.0, flux_nmgy / flux_err_nmgy, np.nan)

        flags = (
            np.asarray(arr[f"{p}flags"], dtype=np.int32)
            if f"{p}flags" in names
            else np.zeros(n, dtype=np.int32)
        )
        mfrac = np.asarray(arr["mfrac"], dtype=np.float32) if "mfrac" in names else np.zeros(n, dtype=np.float32)

        if "psfrec_g" in names:
            pg = np.asarray(arr["psfrec_g"], dtype=np.float64)
            psf_e1, psf_e2 = pg[:, 0], pg[:, 1]
        else:
            psf_e1 = np.full(n, np.nan)
            psf_e2 = np.full(n, np.nan)
        psf_t = np.asarray(arr["psfrec_T"], dtype=np.float64) if "psfrec_T" in names else np.full(n, np.nan)

        chunks.append(
            {
                "meas_id": np.arange(next_id, next_id + n, dtype=np.int64),
                "ra": ra,
                "dec": dec,
                "ra_noshear": ra_ns,
                "dec_noshear": dec_ns,
                "mdet_step": np.full(n, step_name, dtype=object),
                "e1": e1.astype(np.float32),
                "e2": e2.astype(np.float32),
                "weight": np.ones(n, dtype=np.float32),
                "hlr_obs": hlr_obs.astype(np.float32),
                "snr": snr.astype(np.float32),
                "flags": flags,
                "mfrac": mfrac,
                "T": t_val.astype(np.float32),
                "psf_e1": psf_e1.astype(np.float32),
                "psf_e2": psf_e2.astype(np.float32),
                "psf_T": psf_t.astype(np.float32),
                f"flux_{band}": flux_nmgy.astype(np.float32),
                f"flux_err_{band}": flux_err_nmgy.astype(np.float32),
            }
        )
        next_id += n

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

    if not chunks:
        empty: dict[str, np.ndarray] = {
            "meas_id": np.empty(0, dtype=np.int64),
            "ra": np.empty(0, dtype=np.float64),
            "dec": np.empty(0, dtype=np.float64),
            "ra_noshear": np.empty(0, dtype=np.float64),
            "dec_noshear": np.empty(0, dtype=np.float64),
            "mdet_step": np.empty(0, dtype=object),
            "e1": np.empty(0, dtype=np.float32),
            "e2": np.empty(0, dtype=np.float32),
            "weight": np.empty(0, dtype=np.float32),
            "hlr_obs": np.empty(0, dtype=np.float32),
            "snr": np.empty(0, dtype=np.float32),
            "flags": np.empty(0, dtype=np.int32),
            "mfrac": np.empty(0, dtype=np.float32),
            "T": np.empty(0, dtype=np.float32),
            "psf_e1": np.empty(0, dtype=np.float32),
            "psf_e2": np.empty(0, dtype=np.float32),
            "psf_T": np.empty(0, dtype=np.float32),
            f"flux_{band}": np.empty(0, dtype=np.float32),
            f"flux_err_{band}": np.empty(0, dtype=np.float32),
        }
        return MeasuredCatalog.from_arrays(empty, meta)

    merged = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    return MeasuredCatalog.from_arrays(merged, meta)


def run_metadetect_cell(
    image: np.ndarray,
    noise: np.ndarray,
    psf_image: np.ndarray,
    *,
    pixel_scale: float,
    noise_sigma: float,
    config: MetadetectConfig = MetadetectConfig(),
    seed: int = 0,
    wcs: Any | None = None,
    mfrac: np.ndarray | None = None,
    bmask: np.ndarray | None = None,
) -> MeasuredCatalog:
    """Run `metadetect.do_metadetect` on one cell coadd and return a `MeasuredCatalog`."""
    import metadetect

    mbobs = make_ngmix_mbobs(
        image,
        noise,
        psf_image,
        pixel_scale=pixel_scale,
        noise_sigma=noise_sigma,
        mfrac=mfrac,
        bmask=bmask,
    )
    rng = np.random.default_rng(int(seed))
    cfg = build_metadetect_config(config)
    if config.recon_cap is not None:
        cfg["metacal"] = dict(
            cfg["metacal"],
            psf=capped_recon_psf(mbobs[0][0].psf, rng, cap=config.recon_cap),
        )
    raw_results = metadetect.do_metadetect(cfg, mbobs, rng)
    return metadetect_results_to_measured_catalog(
        raw_results,
        band=config.band,
        detection_bands=config.detection_bands,
        zeropoint=config.zeropoint,
        pixel_scale=pixel_scale,
        fitter=config.fitter,
        wcs=wcs,
        spin2=config.spin2,
        reddening=config.reddening,
        adapter_version=config.adapter_version,
        seed_manifest=config.seed_manifest,
    )


def patch_piff_header_wcs_loader() -> None:
    """Allow `des-pizza-cutter` to load Piff models carrying an image-header TPV WCS.

    Replaces `pizza_cutter.des_pizza_cutter._se_image._load_piff_pixmappy` with a loader
    that returns `(psf, psf.wcs[chipnum])` without requiring a `pixmappy` WCS type.
    """
    from pizza_cutter.des_pizza_cutter import _se_image

    @lru_cache(maxsize=_se_image.BIG_IMAGE_CACHE_SIZE)
    def _load_piff_header_wcs(piff_path: str, chipnum: int) -> tuple[Any, Any]:
        psf = _se_image.get_piff_psf(os.path.expandvars(piff_path))
        return psf, psf.wcs[chipnum]

    _se_image._load_piff_pixmappy = _load_piff_header_wcs
