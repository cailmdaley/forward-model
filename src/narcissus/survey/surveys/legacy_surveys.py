"""DESI Legacy Imaging Surveys per-CCD tables as survey-property inputs.

Reads a Legacy Surveys `ccds-annotated-*.fits` table (DR9 or DR10; DECam,
BASS 90Prime or MzLS Mosaic) into the column vocabulary of
`narcissus.contracts.ExposureTable`, plus each CCD's sky corners, ready for
`narcissus.survey.skymaps.ccd_coverage` and `property_maps`.

The tables are public at
`https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/` (for example
`ccds-annotated-90prime-dr9.fits.gz`, 49 MB).
"""

from __future__ import annotations

import numpy as np

__all__ = ["read_legacy_ccds"]

_COLUMNS = (
    "expnum", "ccdname", "filter", "ccd_cuts", "annotated", "mjd_obs", "exptime", "airmass", "fwhm",
    "pixscale_mean", "sig1", "ccdskysb", "psfnorm_mean", "width", "height",
    "ra0", "dec0", "ra1", "dec1", "ra2", "dec2", "ra3", "dec3",
)


def read_legacy_ccds(path: str, *, band: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Read the CCDs of one band that pass the Legacy Surveys quality cuts.

    Keeps rows with `filter == band` and `ccd_cuts == 0`, the CCDs the Legacy
    Surveys pipeline itself used, and drops rows with `annotated == False`,
    whose corner coordinates are unset (zero): DR9 MzLS has 256 of them
    among its `ccd_cuts == 0` z-band rows. Images are calibrated to nanomaggies, so
    `zeropoint` is 22.5 and `noise_var` is `sig1^2`.

    Parameters
    ----------
    path
        `ccds-annotated-*.fits[.gz]` file.
    band
        One-letter band, e.g. `"r"`.

    Returns
    -------
    columns
        `exp_id`, `ccd_id` (index of `ccdname` among the table's names),
        `mjd`, `exptime` (s), `airmass`, `psf_fwhm` (arcsec), `pixel_scale`
        (arcsec), `zeropoint`, `noise_var` (nanomaggies^2 per pixel), `sky_bg`
        (nanomaggies per pixel), `naxis1`, `naxis2`, and `psf_norm`
        (`sqrt(sum PSF^2)` of the PSFEx model, per pixel, so that the PSF
        flux inverse variance is `(psf_norm / sig1)^2`).
    ra, dec
        CCD corners in degrees, shape `(N, 4)`.
    """
    import fitsio

    t = fitsio.read(path, columns=list(_COLUMNS), lower=True)
    t = t[(np.char.strip(t["filter"].astype(str)) == band) & (t["ccd_cuts"] == 0) & t["annotated"]]
    names = np.char.strip(t["ccdname"].astype(str))
    _, ccd_id = np.unique(names, return_inverse=True)
    f8 = lambda name: np.asarray(t[name], dtype=np.float64)  # noqa: E731
    scale = f8("pixscale_mean")
    columns = {
        "exp_id": np.asarray(t["expnum"], dtype=np.int64),
        "ccd_id": ccd_id.astype(np.int32),
        "mjd": f8("mjd_obs"),
        "exptime": f8("exptime"),
        "airmass": f8("airmass"),
        "psf_fwhm": f8("fwhm") * scale,
        "pixel_scale": scale,
        "zeropoint": np.full(len(t), 22.5),
        "noise_var": f8("sig1") ** 2,
        "sky_bg": 10.0 ** (-0.4 * (f8("ccdskysb") - 22.5)) * scale**2,
        "naxis1": np.asarray(t["width"], dtype=np.int32),
        "naxis2": np.asarray(t["height"], dtype=np.int32),
        "psf_norm": f8("psfnorm_mean"),
    }
    ra = np.stack([f8(f"ra{i}") for i in range(4)], axis=1)
    dec = np.stack([f8(f"dec{i}") for i in range(4)], axis=1)
    return columns, ra, dec
