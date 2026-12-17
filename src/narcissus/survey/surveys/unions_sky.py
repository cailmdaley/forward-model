"""UNIONS HEALPix sky-condition map loaders.

Loads UNIONS ShapePipe survey-property `.npz` map bundles and sparse HEALPix
Parquet property tables into `narcissus.contracts.HealpixSkyConditions`.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path

import numpy as np

from narcissus.contracts.conditions import HealpixSkyConditions, Spin2Convention

__all__ = [
    "load_unions_maps_npz",
    "load_unions_sky_parquet",
]

# For a 2D Gaussian PSF with second moment T = 2 sigma^2, FWHM = 2 sqrt(2 ln 2) sigma = 2 sqrt(ln 2 * T).
_SQRT_T_TO_FWHM = 2.0 * math.sqrt(math.log(2.0))

_CATALOG_WEIGHTED_MAP_NAMES: tuple[tuple[str, str], ...] = (
    ("w_psf_g1", "psf_e1"),
    ("w_psf_g2", "psf_e2"),
    ("w_Tratio", "cat_Tratio"),
    ("w_s2n", "cat_s2n"),
    ("w_nep", "cat_nep"),
)

_S_MAP_RENAMES: dict[str, str] = {
    "S_star_T_psf": "star_T_psf",
    "S_star_g1_psf": "star_g1_psf",
    "S_star_g2_psf": "star_g2_psf",
    "S_star_m41_psf": "star_m41_psf",
    "S_star_m42_psf": "star_m42_psf",
    "S_star_dg1": "star_dg1",
    "S_star_dg2": "star_dg2",
    "S_star_dT": "star_dT",
    "S_star_count": "star_density",
    "S_dust_sfd98": "ebv_dust",
    "S_dust_csfd": "dust_csfd",
    "S_dust_gnilc": "dust_gnilc",
    "S_dust_lss": "dust_lss",
    "S_gal_b": "gal_b",
}


def _clean_sentinel(vals: np.ndarray) -> np.ndarray:
    """Replace HEALPix UNSEEN / overflow sentinels with NaN before scattering."""
    v = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(v) & (v > -1e30) & (np.abs(v) < 1e29)
    return np.where(ok, v, np.nan)


def load_unions_maps_npz(
    path: str | Path,
    *,
    spin2: Spin2Convention = Spin2Convention.IAU,
    seeing_fill: float = math.nan,
) -> HealpixSkyConditions:
    """Load a UNIONS ShapePipe HEALPix `.npz` map bundle into `HealpixSkyConditions`.

    Parameters
    ----------
    path
        Path to a `build_maps.py` `.npz` archive containing `nside`, `pix`,
        `N`, `w`, `w2`, `w2e1e1`, `w2e2e2`, and optional `w_*` and `S_*` arrays.
    spin2
        Spin-2 sign convention of the stored PSF and residual ellipticity maps.
    seeing_fill
        Value assigned to `seeing_fwhm` (arcsec) in pixels where `star_T_psf`
        is non-positive or missing (default `NaN`).

    Returns
    -------
    HealpixSkyConditions
        Full-sky RING-ordered HEALPix container with canonical map names.
    """
    with np.load(Path(path)) as npz:
        data = {k: npz[k] for k in npz.files}

    nside = int(data["nside"])
    pix = np.asarray(data["pix"], dtype=np.int64)
    w = np.asarray(data["w"], dtype=np.float64)
    w_safe = np.where(w > 0.0, w, 1.0)

    sparse: dict[str, np.ndarray] = {
        "n_gal": _clean_sentinel(data["N"]),
        "weight_sum": _clean_sentinel(w),
        "sum_w2": _clean_sentinel(data["w2"]),
    }

    sig1 = np.sqrt(np.maximum(_clean_sentinel(data["w2e1e1"]), 0.0)) / w_safe
    sig2 = np.sqrt(np.maximum(_clean_sentinel(data["w2e2e2"]), 0.0)) / w_safe
    sparse["sigma_shape_pix"] = 0.5 * (sig1 + sig2)
    sparse["sigma_e1_pix"] = sig1
    sparse["sigma_e2_pix"] = sig2

    for src, dst in _CATALOG_WEIGHTED_MAP_NAMES:
        if src in data:
            sparse[dst] = _clean_sentinel(data[src]) / w_safe

    for src, dst in _S_MAP_RENAMES.items():
        if src in data:
            sparse[dst] = _clean_sentinel(data[src])

    cond = HealpixSkyConditions.from_sparse(
        nside=nside, pixels=pix, maps=sparse, spin2=spin2, nest=False
    )

    extra: dict[str, np.ndarray] = dict(cond.maps)
    if "star_T_psf" in extra:
        t_psf = extra["star_T_psf"]
        extra["seeing_fwhm"] = np.where(
            t_psf > 0.0, _SQRT_T_TO_FWHM * np.sqrt(np.maximum(t_psf, 0.0)), seeing_fill
        ).astype(np.float32)

    if all(k in extra for k in ("star_g1_psf", "star_g2_psf", "star_dg1", "star_dg2", "star_dT")):
        e1_star = extra["star_g1_psf"] + extra["star_dg1"]
        e2_star = extra["star_g2_psf"] + extra["star_dg2"]
        extra["psf_q1"] = (e1_star * extra["star_dT"]).astype(np.float32)
        extra["psf_q2"] = (e2_star * extra["star_dT"]).astype(np.float32)

    return HealpixSkyConditions(
        nside=cond.nside,
        footprint_mask=cond.footprint_mask,
        maps=extra,
        spin2=cond.spin2,
        nest=cond.nest,
    )


def load_unions_sky_parquet(
    path: str | Path,
    *,
    nside: int,
    columns: Sequence[str] | None = None,
    pixel_column: str = "pix",
    spin2: Spin2Convention = Spin2Convention.IAU,
    nest: bool = False,
    fill_value: float = 0.0,
) -> HealpixSkyConditions:
    """Load a sparse HEALPix Parquet survey-property table into `HealpixSkyConditions`.

    Parameters
    ----------
    path
        Path to a Parquet file containing `pixel_column` and property columns.
    nside
        HEALPix resolution parameter (power of two).
    columns
        Optional subset of property column names to load (in addition to
        `pixel_column`). Loads all non-pixel columns when ``None``.
    pixel_column
        Name of the integer HEALPix pixel-index column.
    spin2
        Spin-2 sign convention of any ellipticity or shear columns stored.
    nest
        Whether pixel indices are NEST-ordered (default RING).
    fill_value
        Value written outside the table's footprint and at non-finite entries.

    Returns
    -------
    HealpixSkyConditions
        Full-sky HEALPix container populated from the table.
    """
    import pyarrow.parquet as pq

    cols = None if columns is None else list(dict.fromkeys([pixel_column, *columns]))
    table = pq.read_table(Path(path), columns=cols)
    pix = table[pixel_column].to_numpy(zero_copy_only=False).astype(np.int64)
    sparse = {
        name: table[name].to_numpy(zero_copy_only=False)
        for name in table.column_names
        if name != pixel_column
    }
    return HealpixSkyConditions.from_sparse(
        nside=nside,
        pixels=pix,
        maps=sparse,
        fill_value=fill_value,
        spin2=spin2,
        nest=nest,
    )
