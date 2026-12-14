"""Narrow `Tractor` / `legacypipe` multi-band photometry and shape adapter.

Wraps `legacypipe` detection and `one_blob` Tractor model fitting on multi-exposure
postage stamps (without forking Tractor internals) and converts fitted source summaries
into a validated `narcissus.contracts.MeasuredCatalog` with nanomaggy fluxes, `float64`
ICRS coordinates, circularized `hlr_obs`, and reduced-shear `(e1, e2)`.

Not differentiable: external measurement pipeline adapter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from narcissus.contracts import MeasuredCatalog, Reddening, Spin2Convention

__all__ = [
    "TractorConfig",
    "TractorExposure",
    "fit_tractor_stamp",
    "run_tractor_stamp",
    "tractor_sources_to_measured_catalog",
]


@dataclass(frozen=True)
class TractorConfig:
    """Configuration for multi-band `Tractor` / `legacypipe` stamp fitting."""

    bands: tuple[str, ...] = ("g", "r", "i", "z")
    detection_bands: tuple[str, ...] | None = None
    apodize: int = 10
    nsatur: int = 2
    all_models: bool = False
    spin2: Any = "IAU"
    reddening: Any = "extincted"
    adapter_version: str = "tractor-legacypipe"
    seed_manifest: Mapping[str, int] | None = None


@dataclass(frozen=True)
class TractorExposure:
    """Single-exposure image, inverse-variance, PSF, and WCS inputs for Tractor."""

    image: np.ndarray
    sig1_nmgy: float
    psf: Any
    fwhm_px: float
    band: str
    cd_matrix: np.ndarray
    name: str
    offset_px: tuple[float, float] = (0.0, 0.0)
    dq: np.ndarray | None = None


def _shape_to_reduced_shear(e1: float, e2: float, *, is_distortion: bool = False) -> tuple[float, float]:
    """Convert optional distortion ellipticity to reduced-shear `(g1, g2)`."""
    if not is_distortion:
        return float(e1), float(e2)
    e_abs = float(np.hypot(e1, e2))
    if e_abs <= 0.0 or e_abs >= 1.0:
        return float(e1), float(e2)
    scale = 1.0 / (1.0 + np.sqrt(max(1.0 - e_abs * e_abs, 0.0)))
    return float(e1) * scale, float(e2) * scale


def tractor_sources_to_measured_catalog(
    sources: Sequence[Mapping[str, Any]],
    *,
    bands: Sequence[str],
    detection_bands: Sequence[str] | None = None,
    spin2: Any = "IAU",
    reddening: Any = "extincted",
    adapter_version: str = "tractor-legacypipe",
    seed_manifest: Mapping[str, int] | None = None,
) -> MeasuredCatalog:
    """Convert Tractor fitted-source dictionaries into a validated `MeasuredCatalog`.

    Each entry in `sources` is expected to provide:
    - `ra`, `dec` [deg, float64]
    - `flux_<band>` and `flux_err_<band>` [nanomaggies] (or `fluxes` / `flux_ivars` dicts)
    - optional `e1`, `e2` (reduced shear), `hlr_obs` (or `shape_r` + `ba` circularized),
      `sersic_n`, `model_type` (`"PSF"`, `"REX"`, `"EXP"`, `"DEV"`, `"SER"`), `flags`, `snr`.
    """
    from narcissus.contracts import (
        CatalogMetadata,
        EllipticityType,
        MeasuredCatalog,
        Reddening,
        Spin2Convention,
    )

    spin2_val = spin2 if isinstance(spin2, Spin2Convention) else Spin2Convention(str(spin2))
    reddening_val = reddening if isinstance(reddening, Reddening) else Reddening(str(reddening))
    band_tuple = tuple(bands)
    det_bands = band_tuple if detection_bands is None else tuple(detection_bands)
    n = len(sources)

    ra = np.empty(n, dtype=np.float64)
    dec = np.empty(n, dtype=np.float64)
    e1 = np.full(n, np.nan, dtype=np.float32)
    e2 = np.full(n, np.nan, dtype=np.float32)
    hlr_obs = np.full(n, np.nan, dtype=np.float32)
    snr = np.full(n, np.nan, dtype=np.float32)
    flags = np.zeros(n, dtype=np.int32)
    sersic_n = np.full(n, np.nan, dtype=np.float32)
    model_types: list[str] = []
    flux_cols = {f"flux_{b}": np.full(n, np.nan, dtype=np.float32) for b in band_tuple}
    flux_err_cols = {f"flux_err_{b}": np.full(n, np.nan, dtype=np.float32) for b in band_tuple}

    for i, src in enumerate(sources):
        ra[i] = float(src["ra"])
        dec[i] = float(src["dec"])
        g1, g2 = _shape_to_reduced_shear(
            float(src.get("e1", 0.0)),
            float(src.get("e2", 0.0)),
            is_distortion=bool(src.get("is_distortion", False)),
        )
        e1[i] = np.float32(g1)
        e2[i] = np.float32(g2)

        if "hlr_obs" in src:
            hlr_obs[i] = np.float32(src["hlr_obs"])
        elif "shape_r" in src:
            # Circularize semi-major half-light radius using axis ratio q = (1 - |g|)/(1 + |g|).
            g_abs = float(np.hypot(g1, g2))
            q = float(src.get("ba", (1.0 - g_abs) / max(1.0 + g_abs, 1e-6)))
            hlr_obs[i] = np.float32(float(src["shape_r"]) * np.sqrt(max(q, 0.0)))
        else:
            hlr_obs[i] = np.float32(0.0)

        flags[i] = np.int32(src.get("flags", 0))
        sersic_n[i] = np.float32(src.get("sersic_n", np.nan))
        model_types.append(str(src.get("model_type", "UNKNOWN")))

        snr_sq = 0.0
        flux_map = src.get("fluxes", {})
        ivar_map = src.get("flux_ivars", {})
        for b in band_tuple:
            f_val = float(src.get(f"flux_{b}", flux_map.get(b, np.nan)))
            if f"flux_err_{b}" in src:
                fe_val = float(src[f"flux_err_{b}"])
            elif b in ivar_map and float(ivar_map[b]) > 0.0:
                fe_val = float(1.0 / np.sqrt(float(ivar_map[b])))
            else:
                fe_val = float("nan")
            flux_cols[f"flux_{b}"][i] = np.float32(f_val)
            flux_err_cols[f"flux_err_{b}"][i] = np.float32(fe_val)
            if np.isfinite(f_val) and np.isfinite(fe_val) and fe_val > 0.0:
                snr_sq += (f_val / fe_val) ** 2

        snr[i] = np.float32(src["snr"]) if "snr" in src else np.float32(np.sqrt(snr_sq))

    columns: dict[str, Any] = {
        "meas_id": np.arange(n, dtype=np.int64),
        "ra": ra,
        "dec": dec,
        "e1": e1,
        "e2": e2,
        "weight": np.ones(n, dtype=np.float32),
        "hlr_obs": hlr_obs,
        "snr": snr,
        "flags": flags,
        "sersic_n": sersic_n,
        "tractor_type": np.asarray(model_types, dtype=object),
        **flux_cols,
        **flux_err_cols,
    }
    meta = CatalogMetadata(
        spin2=spin2_val,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=reddening_val,
        bands=band_tuple,
        detection_bands=det_bands,
        adapter_version=adapter_version,
        seed_manifest=seed_manifest,
    )
    return MeasuredCatalog.from_arrays(columns, meta)


def fit_tractor_stamp(
    exposures: Sequence[TractorExposure],
    *,
    ra0_deg: float,
    dec0_deg: float,
    stamp_size: int,
    target_cd_matrix: np.ndarray,
    config: TractorConfig = TractorConfig(),
) -> list[dict[str, Any]]:
    """Run `legacypipe` detection and `one_blob` Tractor fitting, returning raw source dicts.

    Requires `tractor`, `legacypipe`, and `astrometry.net` in the active environment; does not
    require `pyarrow` or `jax`, so it can run directly inside a `legacypipe` container.
    """
    from astrometry.util.multiproc import multiproc
    from astrometry.util.util import Tan
    from legacypipe.bits import DQ_BITS
    from legacypipe.detection import (
        detection_maps,
        merge_hot_satur,
        run_sed_matched_filters,
        sed_matched_filters,
        segment_and_group_sources,
    )
    from legacypipe.oneblob import one_blob
    from tractor import Catalog, ConstantFitsWcs, ConstantSky, Image, LinearPhotoCal

    class _ImObj:
        def __init__(self, exp: TractorExposure) -> None:
            self.name = exp.name
            self.band = exp.band
            self.fwhm = exp.fwhm_px
            self.sig1 = exp.sig1_nmgy
            self.camera = "generic"

        def get_fwhm(self, *args: Any, **kwargs: Any) -> float:
            return self.fwhm

    def _make_tan(n_px: int, dx: float, dy: float, cd: np.ndarray) -> Any:
        c = np.asarray(cd, dtype=np.float64)
        return Tan(
            float(ra0_deg),
            float(dec0_deg),
            n_px / 2.0 + 1.0 + dx,
            n_px / 2.0 + 1.0 + dy,
            float(c[0, 0]),
            float(c[0, 1]),
            float(c[1, 0]),
            float(c[1, 1]),
            float(n_px),
            float(n_px),
        )

    tims = []
    for exp in exposures:
        if exp.band not in config.bands:
            continue
        img = np.asarray(exp.image, dtype=np.float32)
        wcs = _make_tan(img.shape[0], exp.offset_px[0], exp.offset_px[1], exp.cd_matrix)
        tim = Image(
            data=img,
            inverr=np.full(img.shape, 1.0 / float(exp.sig1_nmgy), dtype=np.float32),
            wcs=ConstantFitsWcs(wcs),
            psf=exp.psf,
            photocal=LinearPhotoCal(1.0, band=exp.band),
            sky=ConstantSky(0.0),
            name=exp.name,
        )
        tim.band = exp.band
        tim.sig1 = exp.sig1_nmgy
        tim.subwcs = wcs
        tim.psf_sigma = exp.fwhm_px / 2.35
        tim.dq = np.zeros(img.shape, dtype=np.int16) if exp.dq is None else np.asarray(exp.dq, dtype=np.int16)
        tim.dq_saturation_bits = DQ_BITS["satur"]
        tim.imobj = _ImObj(exp)
        tim.psfnorm = 1.0
        tim.galnorm = 1.0
        tims.append(tim)

    mp = multiproc()
    target_wcs = _make_tan(int(stamp_size), 0.0, 0.0, target_cd_matrix)
    bands = list(config.bands)
    detmaps, detivs, satmaps = detection_maps(
        tims, target_wcs, bands, mp, apodize=config.apodize, nsatur=config.nsatur
    )
    seds = sed_matched_filters(bands)
    empty_omit = np.array([], dtype=np.int32)
    tnew, newcat, hot = run_sed_matched_filters(
        seds,
        bands,
        detmaps,
        detivs,
        (empty_omit, empty_omit, empty_omit),
        target_wcs,
        nsigma=5.0,
        saturated_pix=satmaps,
        veto_map=None,
        mp=mp,
    )
    if tnew is None or len(tnew) == 0:
        return []
    hot = merge_hot_satur(hot, satmaps)

    blobmap, blobsrcs, blobslices = segment_and_group_sources(hot, tnew, name="stamp")
    cat = Catalog(*newcat)
    cat.freezeAllParams()

    fitted_summaries: list[dict[str, Any]] = []
    for nblob, (iblob, (isrcs, bslc)) in enumerate(enumerate(zip(blobsrcs, blobslices))):
        if len(isrcs) == 0:
            continue
        sy, sx = bslc
        by0, bx0 = sy.start, sx.start
        blobh, blobw = sy.stop - sy.start, sx.stop - sx.start
        blobmask = blobmap[bslc] == iblob
        rr, dd = target_wcs.pixelxy2radec(
            [bx0, bx0, bx0 + blobw, bx0 + blobw],
            [by0, by0 + blobh, by0 + blobh, by0],
        )
        timargs = []
        for tim in tims:
            h, w = tim.shape
            _, x, y = tim.subwcs.radec2pixelxy(rr, dd)
            sx0 = int(np.clip(int(np.floor(x.min())), 0, w - 1))
            sx1 = int(np.clip(int(np.ceil(x.max())), 0, w - 1)) + 1
            sy0 = int(np.clip(int(np.floor(y.min())), 0, h - 1))
            sy1 = int(np.clip(int(np.ceil(y.max())), 0, h - 1)) + 1
            slc = (slice(sy0, sy1), slice(sx0, sx1))
            subwcsobj = tim.subwcs.get_subimage(sx0, sy0, sx1 - sx0, sy1 - sy0)
            timargs.append(
                (
                    tim.getImage()[slc],
                    tim.getInvError()[slc],
                    tim.dq[slc],
                    tim.getWcs().shifted(sx0, sy0),
                    subwcsobj,
                    tim.getPhotoCal(),
                    tim.getSky().shifted(sx0, sy0),
                    tim.getPsf().getShifted(sx0, sy0),
                    tim.name,
                    tim.band,
                    tim.sig1,
                    tim.imobj,
                )
            )
        blob_args = (
            nblob,
            iblob,
            isrcs,
            target_wcs,
            bx0,
            by0,
            blobw,
            blobh,
            blobmask,
            timargs,
            [cat[i] for i in isrcs],
            bands,
            False,
            None,
            False,
            False,
            False,
            np.zeros((blobh, blobw), np.uint8),
            False,
            False,
            [],
        )
        res = one_blob(blob_args)
        if res is None or not hasattr(res, "sources"):
            continue
        for idx_s, src in enumerate(res.sources):
            if src is None:
                continue
            pos = src.getPosition()
            bri = src.getBrightness()
            flux_ivars: dict[str, float] = {}
            for b in bands:
                ivar_col = f"flux_ivar_{b}"
                if hasattr(res, ivar_col):
                    flux_ivars[b] = float(getattr(res, ivar_col)[idx_s])
            summary: dict[str, Any] = {
                "ra": float(pos.ra),
                "dec": float(pos.dec),
                "model_type": type(src).__name__,
                "fluxes": {b: float(bri.getFlux(b)) for b in bands},
                "flux_ivars": flux_ivars,
            }
            if hasattr(src, "shape"):
                sh = src.shape
                summary["e1"] = float(getattr(sh, "e1", 0.0))
                summary["e2"] = float(getattr(sh, "e2", 0.0))
                summary["shape_r"] = float(getattr(sh, "re", 0.0))
            if hasattr(src, "sersicindex"):
                summary["sersic_n"] = float(src.sersicindex.getValue())
            fitted_summaries.append(summary)

    return fitted_summaries


def run_tractor_stamp(
    exposures: Sequence[TractorExposure],
    *,
    ra0_deg: float,
    dec0_deg: float,
    stamp_size: int,
    target_cd_matrix: np.ndarray,
    config: TractorConfig = TractorConfig(),
) -> MeasuredCatalog:
    """Run `legacypipe` detection and `one_blob` Tractor fitting on multi-band stamps.

    Requires `tractor`, `legacypipe`, and `astrometry.net` in the active environment.
    """
    fitted_summaries = fit_tractor_stamp(
        exposures,
        ra0_deg=ra0_deg,
        dec0_deg=dec0_deg,
        stamp_size=stamp_size,
        target_cd_matrix=target_cd_matrix,
        config=config,
    )
    return tractor_sources_to_measured_catalog(
        fitted_summaries,
        bands=config.bands,
        detection_bands=config.detection_bands,
        spin2=config.spin2,
        reddening=config.reddening,
        adapter_version=config.adapter_version,
        seed_manifest=config.seed_manifest,
    )
