"""UNIONS (CFIS) single-exposure metadata from the public CADC archive.

The Canada-France Imaging Survey, the CFHT MegaCam part of UNIONS, observes
the r band (filter r.MP9602) and the u band (u.MP9302) in three dithered
exposures per pointing. The CADC archive publishes every exposure's
metadata through its TAP service (the CAOM2 tables): pointing, filter,
start time, exposure time and telescope elevation. This module queries
them, builds the MegaCam focal plane from one exposure's public FITS
headers, and returns an `ExposureTable` with one row per CCD and the CCD
corners, ready for `narcissus.skymaps.ccd_coverage`.

What the public metadata lack: the image quality (PSF FWHM), the photometric
zeropoint and the sky level and noise of each exposure are not in the CAOM
tables. The Elixir-processed FITS headers carry a zeropoint per camera run
(`PHOT_C`) and SkyProbe transparency, but no image quality or sky noise, and
reading them means downloading 1.6 MB of headers per exposure. Those columns
are therefore `NaN`, and point-source depth cannot be mapped from public
metadata alone.
"""

from __future__ import annotations

from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np

from ..contracts.conditions import ExposureTable
from ..skymaps.geometry import sky_to_tangent_plane
from ..skymaps.synthetic import Camera, project_camera

__all__ = [
    "CADC_TAP",
    "CFIS_FILTERS",
    "query_cfis_exposures",
    "read_cfis_exposures",
    "megacam_camera",
    "cfis_exposure_table",
]

CADC_TAP = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
"""CADC TAP endpoint (synchronous ADQL queries)."""

CFIS_FILTERS = {"r": "r.MP9602", "u": "u.MP9302"}
"""CFIS band name to CFHT MegaCam filter."""

_CFIS_QUERY = (
    "SELECT o.observationID, o.proposal_id, o.targetPosition_coordinates_cval1 AS ra, "
    "o.targetPosition_coordinates_cval2 AS dec, o.environment_elevation AS elevation, "
    "p.time_bounds_lower AS mjd, p.time_exposure AS exptime, p.energy_bandpassName AS filter, "
    "p.quality_flag, p.position_bounds "
    "FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID = p.obsID "
    "WHERE o.collection = 'CFHT' AND p.calibrationLevel = 2 AND p.energy_bandpassName = '{filter}' "
    "AND (o.proposal_project = 'CFIS' OR o.proposal_title LIKE '%CFIS%' OR o.proposal_title LIKE '%UNIONS%')"
)


def query_cfis_exposures(band: str, path: str | Path) -> Path:
    """Download the CFIS exposure list of one band from CADC TAP to a CSV file.

    One synchronous ADQL query of the CAOM2 `Observation` and `Plane` tables
    for the Elixir-processed (`calibrationLevel = 2`) planes of the survey's
    programmes: those with project `CFIS` (2017 to 2022) and those whose
    title names CFIS or UNIONS (the later `P33`/`P34` programmes, including
    UNIONS+). Run it once and read the cached file with `read_cfis_exposures`.

    Parameters
    ----------
    band
        `"r"` or `"u"`.
    path
        Output CSV path.

    Returns
    -------
    Path
        `path`.
    """
    query = _CFIS_QUERY.format(filter=CFIS_FILTERS[band])
    data = urllib.parse.urlencode({"LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
    path = Path(path)
    with urllib.request.urlopen(CADC_TAP, data=data, timeout=900) as response:
        path.write_bytes(response.read())
    return path


def read_cfis_exposures(path: str | Path) -> dict[str, np.ndarray]:
    """Read a CFIS exposure list written by `query_cfis_exposures`.

    Returns
    -------
    dict
        Per exposure: `exp_id` (CFHT odometer number), `ra`, `dec` (pointing,
        degrees), `mjd` (start), `exptime` (s), `airmass` (from the telescope
        elevation by the Kasten & Young 1989 formula), `proposal_id`.
    """
    t = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8",
                      usecols=(0, 1, 2, 3, 4, 5, 6))
    elevation = np.asarray(t["elevation"], dtype=np.float64)
    return {
        "exp_id": np.asarray(t["observationID"], dtype=np.int64),
        "ra": np.asarray(t["ra"], dtype=np.float64),
        "dec": np.asarray(t["dec"], dtype=np.float64),
        "mjd": np.asarray(t["mjd"], dtype=np.float64),
        "exptime": np.asarray(t["exptime"], dtype=np.float64),
        "airmass": _kasten_young(elevation),
        "proposal_id": np.asarray(t["proposal_id"]).astype(str),
    }


def megacam_camera(header_path: str | Path) -> Camera:
    """The MegaCam focal plane from one Elixir-processed exposure's FITS headers.

    Reads the 41 headers of a `<odometer>p.fits.fz` file (the primary and one
    per CCD, public at
    `https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/<odometer>p.fits.fz?fhead=true`),
    evaluates each CCD's WCS at the outer edges of its data section, and
    expresses the corners on the tangent plane at the exposure's pointing
    (`RA_DEG`, `DEC_DEG`). MegaCam does not rotate, so the same corners
    place every exposure.

    Parameters
    ----------
    header_path
        Text file of newline-separated FITS header cards, headers ending in `END`.

    Returns
    -------
    Camera
        40 CCDs of 2048 x 4612 pixels.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    blocks, cards = [], []
    for line in Path(header_path).read_text().splitlines():
        if line.startswith("END") and line[3:].strip() == "":
            blocks.append(fits.Header.fromstring("\n".join(cards), sep="\n"))
            cards = []
        else:
            cards.append(line)
    primary, ccds = blocks[0], blocks[1:]
    ra0, dec0 = float(primary["RA_DEG"]), float(primary["DEC_DEG"])
    corners, scales = [], []
    for h in ccds:
        (x0, x1), (y0, y1) = (tuple(int(v) for v in part.split(":")) for part in h["DATASEC"].strip("[]").split(","))
        wcs = WCS(h, naxis=2)
        x = np.array([x0 - 0.5, x1 + 0.5, x1 + 0.5, x0 - 0.5])
        y = np.array([y0 - 0.5, y0 - 0.5, y1 + 0.5, y1 + 0.5])
        ra, dec = wcs.all_pix2world(x, y, 1)
        corners.append(np.stack(sky_to_tangent_plane(ra, dec, ra0, dec0), axis=-1))
        scales.append(3600.0 * np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))))
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    return Camera(np.array(corners), int(nx), int(ny), float(np.mean(scales)))


def cfis_exposure_table(
    exposures: dict[str, np.ndarray],
    camera: Camera,
    *,
    band: str,
) -> tuple[ExposureTable, np.ndarray, np.ndarray]:
    """One `ExposureTable` row per CCD of every CFIS exposure, with its sky corners.

    Parameters
    ----------
    exposures
        From `read_cfis_exposures`.
    camera
        From `megacam_camera`.
    band
        `"r"` or `"u"`; rows get band `cfis_megacam_<band>`.

    Returns
    -------
    exposures
        The table; `zeropoint`, `sky_bg`, `noise_var`, `gain` and `psf_fwhm`
        are `NaN` (not in the public metadata), image paths are empty.
    ra, dec
        CCD corners in degrees, shape `(rows, 4)`.
    """
    ra, dec, headers = project_camera(camera, exposures["ra"], exposures["dec"])
    n_ccd = camera.corners.shape[0]
    n = ra.shape[0]
    per_ccd = lambda v: np.repeat(np.asarray(v), n_ccd)  # noqa: E731
    nan = np.full(n, np.nan)
    lo, hi = ra.min(axis=1), ra.max(axis=1)
    wrap = hi - lo > 180.0
    shifted = np.where(ra > 180.0, ra - 360.0, ra)
    columns = {
        "exp_id": per_ccd(exposures["exp_id"]),
        "ccd_id": np.tile(np.arange(n_ccd), exposures["exp_id"].size),
        "band": [f"cfis_megacam_{band}"] * n,
        "ra_min": np.where(wrap, shifted.min(axis=1) % 360.0, lo),
        "ra_max": np.where(wrap, shifted.max(axis=1), hi),
        "dec_min": dec.min(axis=1),
        "dec_max": dec.max(axis=1),
        "wcs_header": headers,
        "naxis1": np.full(n, camera.naxis1),
        "naxis2": np.full(n, camera.naxis2),
        "pixel_scale": np.full(n, camera.pixel_scale),
        "trim_offset_x": np.zeros(n),
        "trim_offset_y": np.zeros(n),
        "zeropoint": nan,
        "exptime": per_ccd(exposures["exptime"]),
        "sky_bg": nan,
        "noise_var": nan,
        "gain": nan,
        "blank_sky_var_ratio": np.ones(n),
        "saturation_adu": np.full(n, 65535.0),
        "airmass": per_ccd(exposures["airmass"]),
        "zenith_pa": nan,
        "mjd": per_ccd(exposures["mjd"]),
        "mask_flags": np.zeros(n, dtype=np.int32),
        "image_path": [""] * n,
        "weight_path": [""] * n,
        "mask_path": [""] * n,
        "noise_corr_path": [""] * n,
        "psf_fwhm": nan,
    }
    return ExposureTable.from_columns(columns), ra, dec


def _kasten_young(elevation_deg: np.ndarray) -> np.ndarray:
    """Relative air mass at an apparent elevation (degrees), Kasten & Young (1989)."""
    return 1.0 / (np.sin(np.radians(elevation_deg)) + 0.50572 * (elevation_deg + 6.07995) ** -1.6364)
