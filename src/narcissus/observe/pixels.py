"""Pixel-level observation oracle: ``observe(c, cond, seed) -> c_hat``.

Composes single-exposure C++ GalSim source injection (`images.injection.inject`),
coaddition (`images.coaddition.coadd`, or an inverse-variance Python stack when
SWarp is not installed), source detection and measurement (`measure.sextractor`,
`sep` with GalSim HSM shapes, `measure.metadetect`, or `measure.genshear`), and
truth-to-measured matching (`measure.match.match`).

Returns a dict of equal-length arrays aligned row-for-row to ``c``, with the
same column names as `narcissus.observe.emulated.observe` and ``weight = 0`` for
undetected or cut-rejected objects. Not differentiable: wraps external pixel
rendering and discrete detection codes, and takes an integer ``seed`` instead of
differentiable latents.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from pathlib import Path
import shutil
import tempfile
from typing import Any
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np
from scipy.ndimage import map_coordinates

from narcissus.contracts import (
    BackgroundMode,
    CatalogMetadata,
    EllipticityType,
    ExposureMetadata,
    ExposureTable,
    MeasuredCatalog,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    SurveyConditions,
    TruthCatalog,
)
from narcissus.images import coaddition, injection
from narcissus.measure import genshear, match, metadetect, sextractor

__all__ = ["observe"]


def _infer_band(c: TruthCatalog | Mapping[str, Any], survey: SurveyConditions, cond: Mapping[str, Any]) -> str:
    if cond.get("band") is not None:
        return str(cond["band"])
    if isinstance(c, TruthCatalog) and c.metadata.bands:
        return c.metadata.bands[0]
    if isinstance(c, Mapping):
        for k in c:
            if k.startswith("flux_"):
                return k[len("flux_") :]
    if survey.exposures is not None and len(survey.exposures) > 0:
        return str(survey.exposures.table["band"][0].as_py())
    return "cfis_megacam_r"


def _to_truth_catalog(
    c: TruthCatalog | Mapping[str, Any],
    band: str,
    seed_manifest: dict[str, int],
) -> tuple[TruthCatalog, np.dtype]:
    if isinstance(c, TruthCatalog):
        return c, np.dtype(np.float32)

    ra = np.asarray(c["ra"], dtype=np.float64)
    dec = np.asarray(c["dec"], dtype=np.float64)
    n = ra.shape[0]

    # Preserve caller float precision for output parity with emulated.observe.
    phot_dtype = np.dtype(np.float32)
    for k in ("mag", f"mag_{band}", "flux", f"flux_{band}", "hlr", "size"):
        if k in c:
            dt = np.asarray(c[k]).dtype
            if np.issubdtype(dt, np.floating):
                phot_dtype = dt
                break

    flux_key = f"flux_{band}"
    if flux_key in c:
        flux = np.asarray(c[flux_key], dtype=np.float32)
    elif "flux" in c:
        flux = np.asarray(c["flux"], dtype=np.float32)
    else:
        mag_key = f"mag_{band}" if f"mag_{band}" in c else "mag"
        mag = np.asarray(c[mag_key], dtype=np.float64)
        flux = (10.0 ** ((22.5 - mag) / 2.5)).astype(np.float32)

    def _pair(vec_k: str, c1_k: str, c2_k: str) -> tuple[np.ndarray, np.ndarray]:
        if vec_k in c:
            arr = np.asarray(c[vec_k], dtype=np.float32)
            return arr[:, 0], arr[:, 1]
        a1 = np.asarray(c[c1_k], dtype=np.float32) if c1_k in c else np.zeros(n, dtype=np.float32)
        a2 = np.asarray(c[c2_k], dtype=np.float32) if c2_k in c else np.zeros(n, dtype=np.float32)
        return a1, a2

    e1_int, e2_int = _pair("e_int", "e1_int", "e2_int")
    gamma1, gamma2 = _pair("gamma", "gamma1", "gamma2")
    kappa = np.asarray(c["kappa"], dtype=np.float32) if "kappa" in c else np.zeros(n, dtype=np.float32)

    obj_type = (
        np.asarray(c["object_type"], dtype=np.uint8)
        if "object_type" in c
        else np.full(n, int(ObjectType.GALAXY), dtype=np.uint8)
    )
    morph_type = (
        np.asarray(c["morph_type"], dtype=np.uint8)
        if "morph_type" in c
        else np.where(obj_type == int(ObjectType.STAR), int(MorphType.POINT), int(MorphType.SERSIC)).astype(np.uint8)
    )
    hlr_src = c["hlr"] if "hlr" in c else c.get("size")
    hlr = (
        np.asarray(hlr_src, dtype=np.float32)
        if hlr_src is not None
        else np.where(morph_type == int(MorphType.POINT), np.nan, 0.45).astype(np.float32)
    )
    sersic_n = (
        np.asarray(c["sersic_n"], dtype=np.float32)
        if "sersic_n" in c
        else np.where(morph_type == int(MorphType.POINT), np.nan, 1.0).astype(np.float32)
    )
    bulge_frac = (
        np.asarray(c["bulge_frac"], dtype=np.float32)
        if "bulge_frac" in c
        else np.where(morph_type == int(MorphType.POINT), np.nan, 0.0).astype(np.float32)
    )
    bulge_hlr = (
        np.asarray(c["bulge_hlr"], dtype=np.float32)
        if "bulge_hlr" in c
        else np.full(n, np.nan, dtype=np.float32)
    )

    cols: dict[str, np.ndarray] = {
        "object_id": (
            np.asarray(c["object_id"], dtype=np.int64)
            if "object_id" in c
            else np.arange(1, n + 1, dtype=np.int64)
        ),
        "object_type": obj_type,
        "ra": ra,
        "dec": dec,
        "z_true": np.asarray(c["z_true"], dtype=np.float32) if "z_true" in c else np.full(n, 0.5, dtype=np.float32),
        "e1_int": e1_int,
        "e2_int": e2_int,
        "gamma1": gamma1,
        "gamma2": gamma2,
        "kappa": kappa,
        "weight": np.asarray(c["weight"], dtype=np.float32) if "weight" in c else np.ones(n, dtype=np.float32),
        "sed_id": np.asarray(c["sed_id"], dtype=np.int32) if "sed_id" in c else np.zeros(n, dtype=np.int32),
        "morph_type": morph_type,
        "hlr": hlr,
        "sersic_n": sersic_n,
        "bulge_frac": bulge_frac,
        "bulge_hlr": bulge_hlr,
        "tomo_bin": np.asarray(c["tomo_bin"], dtype=np.int16) if "tomo_bin" in c else np.full(n, -1, dtype=np.int16),
        "inj_tier": np.asarray(c["inj_tier"], dtype=np.uint8) if "inj_tier" in c else np.zeros(n, dtype=np.uint8),
        "inj_weight": np.asarray(c["inj_weight"], dtype=np.float32) if "inj_weight" in c else np.ones(n, dtype=np.float32),
        "pair_id": np.asarray(c["pair_id"], dtype=np.int64) if "pair_id" in c else np.full(n, -1, dtype=np.int64),
        "rot_angle": np.asarray(c["rot_angle"], dtype=np.float32) if "rot_angle" in c else np.zeros(n, dtype=np.float32),
        flux_key: flux,
    }
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(band,),
        seed_manifest=seed_manifest,
    )
    return TruthCatalog.from_arrays(cols, metadata=meta), phot_dtype


class _SeededSurveyProxy:
    """Thin proxy replacing `exposures` with a seed-updated `ExposureTable`."""

    def __init__(self, base: Any, exposures: ExposureTable) -> None:
        self._base = base
        self.exposures = exposures

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _with_seed(survey: SurveyConditions, seed_manifest: dict[str, int]) -> SurveyConditions:
    exps = survey.exposures
    if exps is None:
        raise ValueError("cond['survey'] must carry an ExposureTable.")
    meta = dataclasses.replace(exps.metadata, seed_manifest=seed_manifest)
    seeded_exps = ExposureTable(table=exps.table, metadata=meta)
    if dataclasses.is_dataclass(survey):
        return dataclasses.replace(survey, exposures=seeded_exps)
    return _SeededSurveyProxy(survey, seeded_exps)  # type: ignore[return-value]


def _default_bg(survey: SurveyConditions) -> BackgroundMode:
    if survey.exposures is not None and len(survey.exposures) > 0:
        first_path = str(survey.exposures.table["image_path"][0].as_py())
        if first_path and Path(first_path).exists():
            return BackgroundMode.REAL
    return BackgroundMode.SYNTHETIC


def _has_swarp(cond: Mapping[str, Any]) -> bool:
    if cond.get("swarp_bin") or cond.get("swarp_container"):
        return True
    return (shutil.which("swarp") is not None) or (shutil.which("SWarp") is not None)


def _has_sextractor(cond: Mapping[str, Any]) -> bool:
    cfg = cond.get("sextractor_config")
    if cfg is not None and (cfg.container or shutil.which(cfg.executable)):
        return True
    return (
        shutil.which("source-extractor") is not None
        or shutil.which("sex") is not None
        or sextractor.resolve_container() is not None
    )


def _parse_header(hdr: str | fits.Header) -> fits.Header:
    if isinstance(hdr, fits.Header):
        return hdr.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fits.Header.fromstring(str(hdr), sep="\n")


def _build_union_header(items: list[injection.InjectedExposure], zp_out: float) -> fits.Header:
    """Build a TAN WCS header covering the union of `items` at the first exposure's pixel scale."""
    if len(items) == 1:
        hdr = _parse_header(items[0].header)
        hdr["PHOTZP"] = float(zp_out)
        return hdr

    hdr0 = _parse_header(items[0].header)
    scale_arcsec = sextractor._pixel_scale_from_header(hdr0) or 0.187
    scale_deg = scale_arcsec / 3600.0
    ra_all, dec_all = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for item in items:
            h = _parse_header(item.header)
            w = WCS(h)
            ny, nx = item.science.shape
            c = w.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
            ra_all.append(c[:, 0])
            dec_all.append(c[:, 1])
    ra_cat = np.concatenate(ra_all)
    dec_cat = np.concatenate(dec_all)
    ra0 = 0.5 * float(ra_cat.min() + ra_cat.max())
    dec0 = 0.5 * float(dec_cat.min() + dec_cat.max())
    cos_d = max(float(np.cos(np.deg2rad(dec0))), 1e-6)
    nx_out = int(np.ceil((float(ra_cat.max() - ra_cat.min()) * cos_d) / scale_deg)) + 4
    ny_out = int(np.ceil(float(dec_cat.max() - dec_cat.min()) / scale_deg)) + 4

    cards = [
        ("NAXIS", 2),
        ("NAXIS1", nx_out),
        ("NAXIS2", ny_out),
        ("EQUINOX", 2000.0),
        ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"),
        ("CUNIT1", "deg"),
        ("CRVAL1", ra0),
        ("CRPIX1", 0.5 * (nx_out + 1)),
        ("CD1_1", -scale_deg),
        ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"),
        ("CUNIT2", "deg"),
        ("CRVAL2", dec0),
        ("CRPIX2", 0.5 * (ny_out + 1)),
        ("CD2_1", 0.0),
        ("CD2_2", scale_deg),
        ("PHOTZP", float(zp_out)),
    ]
    return fits.Header(cards)


def _same_wcs(h1: fits.Header, h2: fits.Header) -> bool:
    for k in ("NAXIS1", "NAXIS2"):
        if int(h1.get(k, -1)) != int(h2.get(k, -2)):
            return False
    for k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        if not np.isclose(float(h1.get(k, 0.0)), float(h2.get(k, 0.0)), rtol=1e-9, atol=1e-12):
            return False
    return True


def _coadd_images(
    image_set: injection.ImageSet,
    survey: SurveyConditions,
    cond: Mapping[str, Any],
    band: str,
) -> tuple[np.ndarray, np.ndarray, fits.Header, float]:
    backend = str(cond.get("coadd", "auto")).lower()
    tile_hdr_raw = cond.get("tile_header")
    if tile_hdr_raw is None:
        tile_hdr_raw = getattr(survey, "tile_header", None)

    use_swarp = (backend == "swarp") or (backend == "auto" and tile_hdr_raw is not None and _has_swarp(cond))
    if use_swarp:
        with tempfile.TemporaryDirectory(prefix="narcissus_pixels_coadd_") as tmp:
            cset = coaddition.coadd(
                image_set,
                survey,
                band=band,
                workdir=tmp,
                outdir=tmp,
                tile_header=tile_hdr_raw,
                swarp_bin=cond.get("swarp_bin"),
                container=cond.get("swarp_container"),
                nthreads=int(cond.get("nthreads", 2)),
            )
            sci = cset.read_science().astype(np.float64)
            wht = cset.read_weight().astype(np.float64)
            hdr = cset.read_header()
            zp = float(cond.get("zeropoint", hdr.get("PHOTZP", 30.0)))
            return sci, wht, hdr, zp

    items = [v for (_, _, b), v in image_set.exposures.items() if b == band]
    if not items:
        raise ValueError(f"ImageSet contains no exposures for band {band!r}.")

    first_hdr = _parse_header(items[0].header)
    zp_out = float(cond.get("zeropoint", first_hdr.get("PHOTZP", 30.0)))
    out_hdr = _parse_header(tile_hdr_raw) if tile_hdr_raw is not None else _build_union_header(items, zp_out)
    out_hdr["PHOTZP"] = zp_out
    nx_out, ny_out = int(out_hdr["NAXIS1"]), int(out_hdr["NAXIS2"])

    num = np.zeros((ny_out, nx_out), dtype=np.float64)
    den = np.zeros((ny_out, nx_out), dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs_out = WCS(out_hdr)
        for item in items:
            ehdr = _parse_header(item.header)
            ezp = float(ehdr.get("PHOTZP", zp_out))
            fscale = 10.0 ** (-0.4 * (ezp - zp_out))
            sci_e = np.asarray(item.science, dtype=np.float64) * fscale
            wht_e = np.asarray(item.weight, dtype=np.float64) / (fscale * fscale)

            if _same_wcs(ehdr, out_hdr):
                num += wht_e * sci_e
                den += wht_e
                continue

            wcs_e = WCS(ehdr)
            ny_e, nx_e = sci_e.shape
            # Bounding box of this exposure in the output grid.
            c_sky = wcs_e.all_pix2world([[0, 0], [nx_e - 1, 0], [0, ny_e - 1], [nx_e - 1, ny_e - 1]], 0)
            c_out = wcs_out.all_world2pix(c_sky, 0)
            x0 = max(0, int(np.floor(c_out[:, 0].min())) - 1)
            x1 = min(nx_out, int(np.ceil(c_out[:, 0].max())) + 2)
            y0 = max(0, int(np.floor(c_out[:, 1].min())) - 1)
            y1 = min(ny_out, int(np.ceil(c_out[:, 1].max())) + 2)
            if x1 <= x0 or y1 <= y0:
                continue

            # Local affine approximation across the exposure footprint (exact to sub-0.01 px on a CCD).
            xc = 0.5 * (x0 + x1 - 1)
            yc = 0.5 * (y0 + y1 - 1)
            pts_out = np.array([[xc, yc], [xc + 1.0, yc], [xc, yc + 1.0]], dtype=np.float64)
            pts_sky = wcs_out.all_pix2world(pts_out, 0)
            pts_e = wcs_e.all_world2pix(pts_sky, 0)
            e0 = pts_e[0]
            dex_dx, dey_dx = pts_e[1] - e0
            dex_dy, dey_dy = pts_e[2] - e0

            yy, xx = np.mgrid[y0:y1, x0:x1]
            dx = xx - xc
            dy = yy - yc
            ex = e0[0] + dex_dx * dx + dex_dy * dy
            ey = e0[1] + dey_dx * dx + dey_dy * dy
            inside = (ex >= 0.0) & (ex <= nx_e - 1) & (ey >= 0.0) & (ey <= ny_e - 1)

            sci_r = map_coordinates(sci_e, [ey, ex], order=1, mode="constant", cval=0.0)
            wht_r = map_coordinates(wht_e, [ey, ex], order=1, mode="constant", cval=0.0)
            wht_r = np.where(inside & (wht_r > 0.0), wht_r, 0.0)
            num[y0:y1, x0:x1] += wht_r * sci_r
            den[y0:y1, x0:x1] += wht_r

    sci_out = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
    return sci_out, den, out_hdr, zp_out


def _default_conv_kernel() -> np.ndarray:
    rows = []
    for line in sextractor.DEFAULT_GAUSS_3_7X7_CONV.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("CONV"):
            continue
        rows.append([float(x) for x in s.split()])
    k = np.asarray(rows, dtype=np.float64)
    return k / k.sum()


def _psf_stamp_for_coadd(survey: SurveyConditions, header: fits.Header, band: str) -> np.ndarray | None:
    psf_field = survey.psf_model if survey.psf_model is not None else survey.psf_true
    if psf_field is None or survey.exposures is None or len(survey.exposures) == 0:
        return None
    exp_id = int(survey.exposures.table["exp_id"][0].as_py())
    ccd_id = int(survey.exposures.table["ccd_id"][0].as_py())
    ra_c = 0.5 * (
        float(survey.exposures.table["ra_min"][0].as_py())
        + float(survey.exposures.table["ra_max"][0].as_py())
    )
    dec_c = 0.5 * (
        float(survey.exposures.table["dec_min"][0].as_py())
        + float(survey.exposures.table["dec_max"][0].as_py())
    )
    stamp_obj = psf_field.eval(ra_c, dec_c, exp_id=exp_id, ccd_id=ccd_id, band=band)
    arr = np.asarray(stamp_obj.image, dtype=np.float64)
    return arr / arr.sum()


def _measure_hsm_shapes(
    data: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    psf_stamp: np.ndarray,
    *,
    pixel_scale: float,
    flip_e2: bool,
    stamp_size: int = 33,
) -> tuple[np.ndarray, np.ndarray]:
    import galsim

    n = len(xs)
    e1 = np.full(n, np.nan, dtype=np.float32)
    e2 = np.full(n, np.nan, dtype=np.float32)
    ny, nx = data.shape
    half = stamp_size // 2
    psf_img = galsim.Image(np.ascontiguousarray(psf_stamp, dtype=np.float64), scale=pixel_scale)

    for i in range(n):
        ix = int(round(float(xs[i])))
        iy = int(round(float(ys[i])))
        if ix - half < 0 or ix + half + 1 > nx or iy - half < 0 or iy + half + 1 > ny:
            continue
        cutout = np.ascontiguousarray(data[iy - half : iy + half + 1, ix - half : ix + half + 1], dtype=np.float64)
        gal_img = galsim.Image(cutout, scale=pixel_scale)
        res = galsim.hsm.EstimateShear(gal_img, psf_img, shear_est="REGAUSS", strict=False)
        if res.error_message != "":
            continue
        ce1, ce2 = float(res.corrected_e1), float(res.corrected_e2)
        if not (np.isfinite(ce1) and np.isfinite(ce2)) or (ce1 * ce1 + ce2 * ce2 >= 0.99):
            continue
        sh = galsim.Shear(e1=ce1, e2=ce2)
        e1[i] = np.float32(sh.g1)
        e2[i] = np.float32(-sh.g2 if flip_e2 else sh.g2)
    return e1, e2


def _measure_sep(
    science: np.ndarray,
    weight: np.ndarray,
    header: fits.Header,
    *,
    band: str,
    zeropoint: float,
    survey: SurveyConditions,
    cond: Mapping[str, Any],
    seed_manifest: dict[str, int],
) -> MeasuredCatalog:
    import sep

    data = np.ascontiguousarray(science, dtype=np.float64)
    good_w = np.isfinite(weight) & (weight > 0.0)
    mask = ~good_w
    err = np.where(good_w, 1.0 / np.sqrt(np.where(good_w, weight, 1.0)), 1e10).astype(np.float64)

    if cond.get("subtract_back", False):
        bkg = sep.Background(data, mask=mask)
        data = data - bkg.back()

    thresh = float(cond.get("detect_thresh", 1.0))
    minarea = int(cond.get("detect_minarea", 3))
    filter_type = str(cond.get("filter_type", "conv"))
    kernel = _default_conv_kernel()
    sep.set_extract_pixstack(max(3_000_000, data.size // 2))
    objs = sep.extract(
        data,
        thresh=thresh,
        err=err,
        mask=mask,
        minarea=minarea,
        filter_kernel=kernel,
        filter_type=filter_type,
        deblend_nthresh=32,
        deblend_cont=0.002,
    )

    n = len(objs)
    pixel_scale = sextractor._pixel_scale_from_header(header) or 0.187
    flux_scale = float(10.0 ** (0.4 * (22.5 - zeropoint)))

    if n == 0:
        empty = {
            "meas_id": np.empty(0, dtype=np.int64),
            "ra": np.empty(0, dtype=np.float64),
            "dec": np.empty(0, dtype=np.float64),
            "e1": np.empty(0, dtype=np.float32),
            "e2": np.empty(0, dtype=np.float32),
            "weight": np.empty(0, dtype=np.float32),
            "hlr_obs": np.empty(0, dtype=np.float32),
            "snr": np.empty(0, dtype=np.float32),
            "flags": np.empty(0, dtype=np.int32),
            f"flux_{band}": np.empty(0, dtype=np.float32),
            f"flux_err_{band}": np.empty(0, dtype=np.float32),
        }
        meta = CatalogMetadata(
            spin2=Spin2Convention.IAU,
            ellipticity_type=EllipticityType.SHEAR,
            reddening=Reddening.EXTINCTED,
            bands=(band,),
            detection_bands=(band,),
            adapter_version="sep-hsm-v1",
            seed_manifest=seed_manifest,
        )
        return MeasuredCatalog.from_arrays(empty, metadata=meta)

    x = np.asarray(objs["x"], dtype=np.float64)
    y = np.asarray(objs["y"], dtype=np.float64)
    a_raw = np.asarray(objs["a"], dtype=np.float64)
    b_raw = np.asarray(objs["b"], dtype=np.float64)
    t_raw = np.asarray(objs["theta"], dtype=np.float64)
    a = np.where(np.isfinite(a_raw) & (a_raw > 0.5), a_raw, 0.5)
    b = np.minimum(np.where(np.isfinite(b_raw) & (b_raw > 0.5), b_raw, 0.5), a)
    theta = np.clip(np.where(np.isfinite(t_raw), t_raw, 0.0), -0.5 * np.pi + 1e-6, 0.5 * np.pi - 1e-6)

    kronrad, krflag = sep.kron_radius(data, x, y, a, b, theta, 6.0, mask=mask)
    kronrad = np.where(np.isfinite(kronrad) & (kronrad > 0.0), np.clip(kronrad, 1.0, 10.0), 2.5)
    r_eff = np.maximum(2.5 * kronrad * np.sqrt(a * b), 3.5)
    use_circle = (r_eff <= 3.5) | (krflag != 0)

    flux_e, fluxerr_e, eflag = sep.sum_ellipse(
        data, x, y, a, b, theta, 2.5 * kronrad, err=err, mask=mask, subpix=5
    )
    flux_c, fluxerr_c, cflag = sep.sum_circle(data, x, y, 3.5, err=err, mask=mask, subpix=5)
    flux_adu = np.where(use_circle, flux_c, flux_e)
    fluxerr_adu = np.where(use_circle, fluxerr_c, fluxerr_e)
    flags = (np.asarray(objs["flag"], dtype=np.int32) | np.where(use_circle, cflag, eflag).astype(np.int32))

    rmax = np.maximum(6.0 * a, 10.0)
    r_half, _ = sep.flux_radius(data, x, y, rmax, 0.5, normflux=np.maximum(flux_adu, 1e-12), subpix=5)
    hlr_obs = np.where(np.isfinite(r_half) & (r_half > 0.0), r_half * pixel_scale, np.nan).astype(np.float32)

    flux_nmgy = (flux_adu * flux_scale).astype(np.float32)
    flux_err_nmgy = (fluxerr_adu * flux_scale).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(flux_err_nmgy > 0.0, flux_nmgy / flux_err_nmgy, np.nan).astype(np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header)
        ra, dec = wcs.all_pix2world(x, y, 0)

    e1 = np.full(n, np.nan, dtype=np.float32)
    e2 = np.full(n, np.nan, dtype=np.float32)
    if cond.get("measure_shapes", True):
        psf_stamp = _psf_stamp_for_coadd(survey, header, band)
        if psf_stamp is not None:
            cd_det = float(header.get("CD1_1", -1.0)) * float(header.get("CD2_2", 1.0)) - float(
                header.get("CD1_2", 0.0)
            ) * float(header.get("CD2_1", 0.0))
            # GalSim's IAU tangent plane has (+u = West = -RA, +v = North = +Dec), matching standard
            # astronomical images where CD1_1 < 0, CD2_2 > 0 (det < 0); flip g2 only when det > 0.
            e1, e2 = _measure_hsm_shapes(
                data, x, y, psf_stamp, pixel_scale=pixel_scale, flip_e2=(cd_det > 0.0)
            )

    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(band,),
        detection_bands=(band,),
        adapter_version="sep-hsm-v1",
        seed_manifest=seed_manifest,
    )
    return MeasuredCatalog.from_arrays(
        {
            "meas_id": np.arange(1, n + 1, dtype=np.int64),
            "ra": np.asarray(ra, dtype=np.float64),
            "dec": np.asarray(dec, dtype=np.float64),
            "e1": e1,
            "e2": e2,
            "weight": np.ones(n, dtype=np.float32),
            "hlr_obs": hlr_obs,
            "snr": snr,
            "flags": flags,
            f"flux_{band}": flux_nmgy,
            f"flux_err_{band}": flux_err_nmgy,
        },
        metadata=meta,
    )


def _measure_genshear(
    science: np.ndarray,
    weight: np.ndarray,
    header: fits.Header,
    *,
    band: str,
    zeropoint: float,
    survey: SurveyConditions,
    cond: Mapping[str, Any],
    seed_manifest: dict[str, int],
) -> MeasuredCatalog:
    psf_stamp = _psf_stamp_for_coadd(survey, header, band)
    if psf_stamp is None:
        psf_stamp = _default_conv_kernel()
    good_w = np.isfinite(weight) & (weight > 0.0)
    noise_var = np.where(good_w, 1.0 / np.where(good_w, weight, 1.0), 1e20)
    det = genshear.psf_matched_detect(
        science,
        psf_stamp,
        noise_var,
        threshold_sigma=float(cond.get("detect_thresh", 5.0)),
    )
    n = len(det["x"])
    flux_scale = float(10.0 ** (0.4 * (22.5 - zeropoint)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        ra, dec = WCS(header).all_pix2world(det["x"], det["y"], 0)
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(band,),
        detection_bands=(band,),
        adapter_version="genshear-psf-detect-v1",
        seed_manifest=seed_manifest,
    )
    return MeasuredCatalog.from_arrays(
        {
            "meas_id": np.arange(1, n + 1, dtype=np.int64),
            "ra": np.asarray(ra, dtype=np.float64),
            "dec": np.asarray(dec, dtype=np.float64),
            "e1": np.full(n, np.nan, dtype=np.float32),
            "e2": np.full(n, np.nan, dtype=np.float32),
            "weight": np.ones(n, dtype=np.float32),
            "hlr_obs": np.full(n, np.nan, dtype=np.float32),
            "snr": det["snr"].astype(np.float32),
            "flags": np.zeros(n, dtype=np.int32),
            f"flux_{band}": (det["flux"] * flux_scale).astype(np.float32),
            f"flux_err_{band}": (det["flux_err"] * flux_scale).astype(np.float32),
        },
        metadata=meta,
    )


def _measure_coadd(
    science: np.ndarray,
    weight: np.ndarray,
    header: fits.Header,
    *,
    band: str,
    zeropoint: float,
    survey: SurveyConditions,
    cond: Mapping[str, Any],
    seed_manifest: dict[str, int],
) -> MeasuredCatalog:
    method = str(cond.get("measure", "auto")).lower()
    if method == "auto":
        method = "sextractor" if _has_sextractor(cond) else "sep"

    if method == "sextractor":
        with tempfile.TemporaryDirectory(prefix="narcissus_pixels_sex_") as tmp:
            sci_path = Path(tmp) / "coadd.fits"
            wht_path = Path(tmp) / "coadd_weight.fits"
            fits.PrimaryHDU(data=science.astype(np.float32), header=header).writeto(sci_path)
            fits.PrimaryHDU(data=weight.astype(np.float32), header=header).writeto(wht_path)
            cfg = cond.get("sextractor_config") or sextractor.SExtractorConfig(
                band=band, zeropoint=zeropoint, seed_manifest=seed_manifest
            )
            return sextractor.run_sextractor(sci_path, wht_path, config=cfg)  # type: ignore[return-value]

    if method == "sep":
        return _measure_sep(
            science,
            weight,
            header,
            band=band,
            zeropoint=zeropoint,
            survey=survey,
            cond=cond,
            seed_manifest=seed_manifest,
        )

    if method == "metadetect":
        psf_stamp = _psf_stamp_for_coadd(survey, header, band)
        if psf_stamp is None:
            raise ValueError("measure='metadetect' requires a PSF model on cond['survey'].")
        good_w = np.isfinite(weight) & (weight > 0.0)
        noise_sigma = float(np.median(1.0 / np.sqrt(weight[good_w])))
        rng = np.random.default_rng(seed_manifest["measurement"])
        noise_img = rng.normal(0.0, noise_sigma, size=science.shape)
        pixel_scale = sextractor._pixel_scale_from_header(header) or 0.187
        cfg = cond.get("metadetect_config") or metadetect.MetadetectConfig(
            band=band, zeropoint=zeropoint, seed_manifest=seed_manifest
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header)
        return metadetect.run_metadetect_cell(
            science,
            noise_img,
            psf_stamp,
            pixel_scale=pixel_scale,
            noise_sigma=noise_sigma,
            config=cfg,
            seed=seed_manifest["measurement"],
            wcs=wcs,
        )

    if method == "genshear":
        return _measure_genshear(
            science,
            weight,
            header,
            band=band,
            zeropoint=zeropoint,
            survey=survey,
            cond=cond,
            seed_manifest=seed_manifest,
        )

    raise ValueError(f"Unsupported measure backend {method!r}; expected 'auto', 'sextractor', 'sep', 'metadetect', or 'genshear'.")


def observe(
    c: TruthCatalog | Mapping[str, Any],
    cond: Mapping[str, Any],
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Run the full pixel-level observation oracle on truth catalogue ``c``.

    Composes `images.injection.inject` -> coaddition -> source detection and
    measurement -> `measure.match.match`, returning a dict of length-``N``
    NumPy arrays aligned row-for-row with ``c``:

    - ``ra``, ``dec``: measured positions where detected, true positions otherwise.
    - ``p_det``: ``1`` where matched to a detection, ``0`` otherwise.
    - ``weight``: ``1`` where detected and passing ``cond.get("selection")``, ``0`` otherwise.
    - ``mag``, ``hlr``, ``snr``, ``e1``, ``e2``: measured quantities (``NaN`` where undetected).

    Not differentiable: wraps external pixel rendering and discrete detection
    codes, and takes an integer ``seed`` rather than differentiable latents.
    """
    survey: SurveyConditions = cond["survey"]
    band = _infer_band(c, survey, cond)
    rng = np.random.default_rng(int(seed))
    seed_manifest = {
        "shot_noise": int(rng.integers(1, 2**31 - 1)),
        "background": int(rng.integers(1, 2**31 - 1)),
        "measurement": int(rng.integers(1, 2**31 - 1)),
    }
    truth, phot_dtype = _to_truth_catalog(c, band, seed_manifest)
    seeded_survey = _with_seed(survey, seed_manifest)

    bg = cond.get("bg")
    bg_mode = _default_bg(seeded_survey) if bg is None else bg
    image_set = injection.inject(
        truth,
        seeded_survey,
        bg=bg_mode,
        band=band,
        background_images=cond.get("background_images"),
        include_shot_noise=bool(cond.get("include_shot_noise", True)),
        apply_lensing_mu=bool(cond.get("apply_lensing_mu", True)),
    )

    science, weight_map, header, zp_out = _coadd_images(image_set, seeded_survey, cond, band)
    measured = _measure_coadd(
        science,
        weight_map,
        header,
        band=band,
        zeropoint=zp_out,
        survey=seeded_survey,
        cond=cond,
        seed_manifest=seed_manifest,
    )

    flux_col = f"flux_{band}"
    matched = match(
        truth,
        measured,
        band=band,
        match_radius_arcsec=float(cond.get("match_radius_arcsec", 0.5)),
        unmatched_cost=float(cond.get("unmatched_cost", 1.5)),
        dmag_limit=float(cond.get("dmag_limit", 1.5)),
        injected=image_set.injected,
        injection_flag=image_set.injection_flags,
        include_measured_columns=("ra", "dec", flux_col, "hlr_obs", "snr", "e1", "e2"),
    )

    det = np.asarray(matched["detected"], dtype=bool)
    ra_meas = np.asarray(matched["ra"], dtype=np.float64)
    dec_meas = np.asarray(matched["dec"], dtype=np.float64)
    ra_out = np.where(det & np.isfinite(ra_meas), ra_meas, np.asarray(truth["ra"], dtype=np.float64))
    dec_out = np.where(det & np.isfinite(dec_meas), dec_meas, np.asarray(truth["dec"], dtype=np.float64))

    flux_meas = np.asarray(matched[flux_col], dtype=np.float64)
    mag_meas = np.full(len(truth), np.nan, dtype=np.float64)
    pos = det & np.isfinite(flux_meas) & (flux_meas > 0.0)
    mag_meas[pos] = 22.5 - 2.5 * np.log10(flux_meas[pos])

    hlr_meas = np.asarray(matched["hlr_obs"], dtype=phot_dtype)
    snr_meas = np.asarray(matched["snr"], dtype=phot_dtype)
    e1_meas = np.asarray(matched["e1"], dtype=phot_dtype)
    e2_meas = np.asarray(matched["e2"], dtype=phot_dtype)
    p_det = det.astype(phot_dtype)

    out: dict[str, np.ndarray] = {
        "ra": ra_out,
        "dec": dec_out,
        "p_det": p_det,
        "weight": p_det.copy(),
        "mag": mag_meas.astype(phot_dtype),
        "hlr": hlr_meas,
        "snr": snr_meas,
        "e1": e1_meas,
        "e2": e2_meas,
    }

    sel: Mapping[str, tuple[Any, ...]] = cond.get("selection") or {}
    if sel:
        keep = det.copy()
        for col, spec in sel.items():
            lo, hi = spec[0], spec[1]
            val = out[col]
            keep &= np.isfinite(val)
            if lo is not None:
                keep &= val >= float(lo)
            if hi is not None:
                keep &= val <= float(hi)
        out["weight"] = keep.astype(phot_dtype)

    return out
