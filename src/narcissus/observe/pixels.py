"""Pixel-level observation oracle: ``observe(c, cond, seed) -> c_hat``.

Composes single-exposure C++ GalSim injection (`images.injection.inject`),
coaddition (`images.coaddition.coadd` with explicit ``cond["coadd"]``), a
measurement adapter (explicit ``cond["measure"]``: ``"sextractor"``, ``"sep"``,
``"metadetect"``, or ``"genshear"``), and Hungarian matching (`measure.match`).

Returns length-``n`` NumPy arrays aligned to ``c`` matching
`narcissus.observe.emulated.observe`: ``ra``, ``dec``, ``p_det``, ``weight``,
``mag``, ``hlr``, ``snr``, and ``e`` ``(n, 2)``. Not differentiable: takes an
integer ``seed``.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import tempfile
from typing import Any
import warnings

from astropy.wcs import FITSFixedWarning, WCS
import numpy as np

from narcissus.contracts import (
    BackgroundMode,
    CatalogMetadata,
    EllipticityType,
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
from narcissus.measure import genshear, match, metadetect, sep, sextractor

__all__ = ["observe"]


def _to_truth_catalog(
    c: TruthCatalog | Mapping[str, Any], band: str, seed_manifest: dict[str, int]
) -> tuple[TruthCatalog, np.dtype]:
    if isinstance(c, TruthCatalog):
        return c, np.dtype(np.float32)
    ra, dec = np.asarray(c["ra"], dtype=np.float64), np.asarray(c["dec"], dtype=np.float64)
    n = ra.shape[0]
    phot_dtype = np.asarray(c["mag"]).dtype
    flux = (10.0 ** ((22.5 - np.asarray(c["mag"], dtype=np.float64)) / 2.5)).astype(np.float32)
    e_int, gamma = np.asarray(c["e_int"], dtype=np.float32), np.asarray(c["gamma"], dtype=np.float32)
    kappa = np.asarray(c["kappa"], dtype=np.float32) if "kappa" in c else np.zeros(n, dtype=np.float32)
    cols = {
        "object_id": np.arange(1, n + 1, dtype=np.int64),
        "object_type": np.full(n, int(ObjectType.GALAXY), dtype=np.uint8),
        "ra": ra, "dec": dec,
        "z_true": np.full(n, 0.5, dtype=np.float32),
        "e1_int": e_int[:, 0], "e2_int": e_int[:, 1],
        "gamma1": gamma[:, 0], "gamma2": gamma[:, 1], "kappa": kappa,
        "weight": np.ones(n, dtype=np.float32), "sed_id": np.zeros(n, dtype=np.int32),
        "morph_type": np.full(n, int(MorphType.SERSIC), dtype=np.uint8),
        "hlr": np.asarray(c["hlr"], dtype=np.float32),
        "sersic_n": np.ones(n, dtype=np.float32),
        "bulge_frac": np.zeros(n, dtype=np.float32),
        "bulge_hlr": np.full(n, np.nan, dtype=np.float32),
        "tomo_bin": np.full(n, -1, dtype=np.int16),
        "inj_tier": np.zeros(n, dtype=np.uint8),
        "inj_weight": np.ones(n, dtype=np.float32),
        "pair_id": np.full(n, -1, dtype=np.int64),
        "rot_angle": np.zeros(n, dtype=np.float32),
        f"flux_{band}": flux,
    }
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU, ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED, bands=(band,), seed_manifest=seed_manifest,
    )
    return TruthCatalog.from_arrays(cols, metadata=meta), phot_dtype


def _psf_stamp(survey: SurveyConditions, band: str) -> np.ndarray | None:
    psf_field = survey.psf_model if survey.psf_model is not None else survey.psf_true
    if psf_field is None or survey.exposures is None or len(survey.exposures) == 0:
        return None
    t = survey.exposures.table
    ra_c = 0.5 * (float(t["ra_min"][0].as_py()) + float(t["ra_max"][0].as_py()))
    dec_c = 0.5 * (float(t["dec_min"][0].as_py()) + float(t["dec_max"][0].as_py()))
    arr = np.asarray(
        psf_field.eval(ra_c, dec_c, exp_id=int(t["exp_id"][0].as_py()), ccd_id=int(t["ccd_id"][0].as_py()), band=band).image,
        dtype=np.float64,
    )
    return arr / arr.sum()


def _measure(
    cset: coaddition.CoaddSet, survey: SurveyConditions, cond: Mapping[str, Any], band: str, seed_manifest: dict[str, int]
) -> MeasuredCatalog:
    method = str(cond["measure"]).lower()
    header = cset.read_header()
    zp = float(header.get("PHOTZP", 30.0))
    if method == "sextractor":
        cfg = sextractor.SExtractorConfig(band=band, zeropoint=zp, seed_manifest=seed_manifest)
        return sextractor.run_sextractor(cset.science_path, cset.weight_path, config=cfg)  # type: ignore[return-value]
    if method == "sep":
        cfg = sep.SepConfig(band=band, zeropoint=zp, seed_manifest=seed_manifest)
        return sep.run_sep(cset.science_path, cset.weight_path, config=cfg, psf_stamp=_psf_stamp(survey, band))
    sci, wht = cset.read_science().astype(np.float64), cset.read_weight().astype(np.float64)
    psf_stamp = _psf_stamp(survey, band)
    good_w = np.isfinite(wht) & (wht > 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header)
    if method == "metadetect":
        noise_sigma = float(np.median(1.0 / np.sqrt(wht[good_w])))
        noise_img = np.random.default_rng(seed_manifest["measurement"]).normal(0.0, noise_sigma, size=sci.shape)
        cfg = metadetect.MetadetectConfig(band=band, zeropoint=zp, seed_manifest=seed_manifest)
        return metadetect.run_metadetect_cell(
            sci, noise_img, psf_stamp, pixel_scale=sextractor._pixel_scale_from_header(header) or 0.187,
            noise_sigma=noise_sigma, config=cfg, seed=seed_manifest["measurement"], wcs=wcs,
        )
    if method == "genshear":
        det = genshear.psf_matched_detect(sci, psf_stamp, np.where(good_w, 1.0 / np.where(good_w, wht, 1.0), 1e20))
        n, fscale = len(det["x"]), float(10.0 ** (0.4 * (22.5 - zp)))
        ra, dec = wcs.all_pix2world(det["x"], det["y"], 0)
        nan = np.full(n, np.nan, dtype=np.float32)
        meta = CatalogMetadata(
            spin2=Spin2Convention.IAU, ellipticity_type=EllipticityType.SHEAR, reddening=Reddening.EXTINCTED,
            bands=(band,), detection_bands=(band,), adapter_version="genshear-psf-detect-v1", seed_manifest=seed_manifest,
        )
        return MeasuredCatalog.from_arrays(
            {
                "meas_id": np.arange(1, n + 1, dtype=np.int64), "ra": np.asarray(ra, dtype=np.float64),
                "dec": np.asarray(dec, dtype=np.float64), "e1": nan, "e2": nan, "weight": np.ones(n, dtype=np.float32),
                "hlr_obs": nan, "snr": det["snr"].astype(np.float32), "flags": np.zeros(n, dtype=np.int32),
                f"flux_{band}": (det["flux"] * fscale).astype(np.float32),
                f"flux_err_{band}": (det["flux_err"] * fscale).astype(np.float32),
            },
            metadata=meta,
        )
    raise ValueError(f"cond['measure'] must be 'sextractor', 'sep', 'metadetect', or 'genshear'; got {method!r}.")


def observe(c: TruthCatalog | Mapping[str, Any], cond: Mapping[str, Any], seed: int = 0) -> dict[str, np.ndarray]:
    """Run the pixel oracle on truth catalogue ``c`` using explicit ``cond["coadd"]`` and ``cond["measure"]``."""
    survey: SurveyConditions = cond["survey"]
    band = str(cond["band"])
    rng = np.random.default_rng(int(seed))
    seed_manifest = {k: int(rng.integers(1, 2**31 - 1)) for k in ("shot_noise", "background", "measurement")}
    truth, phot_dtype = _to_truth_catalog(c, band, seed_manifest)
    exps = survey.exposures
    seeded_survey = dataclasses.replace(
        survey, exposures=ExposureTable(exps.table, dataclasses.replace(exps.metadata, seed_manifest=seed_manifest))
    )

    image_set = injection.inject(truth, seeded_survey, bg=cond.get("bg", BackgroundMode.SYNTHETIC), band=band)
    with tempfile.TemporaryDirectory(prefix="narcissus_pixels_") as tmp:
        cset = coaddition.coadd(image_set, seeded_survey, backend=str(cond["coadd"]), band=band, workdir=tmp, outdir=tmp)
        measured = _measure(cset, seeded_survey, cond, band, seed_manifest)

    flux_col = f"flux_{band}"
    matched = match(
        truth, measured, band=band, injected=image_set.injected, injection_flag=image_set.injection_flags,
        include_measured_columns=("ra", "dec", flux_col, "hlr_obs", "snr", "e1", "e2"),
    )

    det = np.asarray(matched["detected"], dtype=bool)
    ra_m, dec_m = np.asarray(matched["ra"], dtype=np.float64), np.asarray(matched["dec"], dtype=np.float64)
    flux_m = np.asarray(matched[flux_col], dtype=np.float64)
    mag_m = np.full(len(truth), np.nan, dtype=np.float64)
    pos = det & np.isfinite(flux_m) & (flux_m > 0.0)
    mag_m[pos] = 22.5 - 2.5 * np.log10(flux_m[pos])
    p_det = det.astype(phot_dtype)

    out: dict[str, np.ndarray] = {
        "ra": np.where(det & np.isfinite(ra_m), ra_m, np.asarray(truth["ra"], dtype=np.float64)),
        "dec": np.where(det & np.isfinite(dec_m), dec_m, np.asarray(truth["dec"], dtype=np.float64)),
        "p_det": p_det, "weight": p_det.copy(),
        "mag": mag_m.astype(phot_dtype), "hlr": np.asarray(matched["hlr_obs"], dtype=phot_dtype),
        "snr": np.asarray(matched["snr"], dtype=phot_dtype),
        "e": np.column_stack([matched["e1"], matched["e2"]]).astype(phot_dtype),
    }

    sel: Mapping[str, tuple[Any, ...]] = cond.get("selection") or {}
    if sel:
        keep = det.copy()
        for col, spec in sel.items():
            val = out[col]
            keep &= np.isfinite(val)
            if spec[0] is not None:
                keep &= val >= float(spec[0])
            if spec[1] is not None:
                keep &= val <= float(spec[1])
        out["weight"] = keep.astype(phot_dtype)
    return out
