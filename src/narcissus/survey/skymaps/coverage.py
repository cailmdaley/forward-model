"""Survey-property maps accumulated from per-CCD exposure rows.

Each CCD of each exposure is a spherical polygon on the sky. `ccd_coverage`
rasterises every polygon once, at a fine HEALPix resolution `nside_render`,
and records for every output pixel (at the coarser `nside`) which CCDs cover
it and what fraction of its area each one covers. That sparse table,
`Coverage`, is the only geometric step: every survey-property map (exposure
count, exposure time, mean and extremal seeing, airmass, sky brightness,
point-source depth) is then a weighted reduction of one per-CCD quantity over
it, written in JAX so the maps are differentiable with respect to the per-CCD
quantities.

The fine rasterisation is kept as NEST pixel ranges, never expanded to
individual fine pixels, so its cost grows with the CCD perimeter rather than
its area and `nside_render` can be far finer than the output map.
`ccd_coverage_by_region` builds the same table one sky region at a time, so
a survey of any size maps in bounded memory.

Maps are sparse: arrays aligned with `Coverage.pixels`, the sorted NEST
indices of the output pixels touched by any CCD. `to_healpix` and
`to_healsparse` turn them into a dense HEALPix map or a HealSparse map.

Conventions
-----------
All maps are averages over the *covered* part of each output pixel; the
covered fraction itself is `Coverage.fracarea`. Fluxes are in nanomaggies
(AB magnitude `m = 22.5 - 2.5 log10 F`). A CCD's `zeropoint` is the AB
magnitude of one ADU in its image, and `noise_var` its per-pixel noise
variance in ADU^2, as in `narcissus.contracts.ExposureTable`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import math

import hpgeom as hpg
import jax
import jax.numpy as jnp
import numpy as np

from ...contracts import ExposureTable

__all__ = [
    "Coverage",
    "ccd_corners",
    "ccd_coverage",
    "ccd_coverage_by_region",
    "coverage_sum",
    "coverage_mean",
    "coverage_min",
    "coverage_max",
    "flux_ivar",
    "depth_mag",
    "property_maps",
    "to_healpix",
    "to_healsparse",
]

_CHUNK = 8192
"""Polygons rasterised at a time, bounding the temporary arrays."""

_FWHM_TO_NEA = math.pi / (2.0 * math.log(2.0))
"""Noise-equivalent area of a Gaussian PSF in units of FWHM^2: 4 pi sigma^2."""


@dataclass(frozen=True)
class Coverage:
    """Which CCDs cover which output pixels, and by how much.

    Attributes
    ----------
    nside
        Output HEALPix resolution (NEST ordering).
    nside_render
        Resolution at which the CCD polygons were rasterised; areas are
        multiples of `(nside / nside_render)^2`.
    pixels
        Sorted NEST indices of the `P` output pixels touched by at least one CCD, shape `(P,)`.
    row
        CCD row of each of the `K` (CCD, pixel) pairs, shape `(K,)`.
    index
        Position in `pixels` of each pair, shape `(K,)`.
    area
        Fraction of the output pixel covered by that CCD, in `(0, 1]`, shape `(K,)`,
        `float32` (exact for `nside_render / nside <= 4096`).
    fracarea
        Fraction of each output pixel covered by at least one CCD, shape `(P,)`.
    """

    nside: int
    nside_render: int
    pixels: np.ndarray
    row: np.ndarray
    index: np.ndarray
    area: np.ndarray
    fracarea: np.ndarray


def ccd_corners(exposures: Mapping[str, np.ndarray] | ExposureTable) -> tuple[np.ndarray, np.ndarray]:
    """Sky corners of each CCD from its WCS header.

    Parameters
    ----------
    exposures
        Rows with `wcs_header` (FITS header text), `naxis1` and `naxis2`;
        an `ExposureTable` or any mapping of column name to array.

    Returns
    -------
    ra, dec
        Corner coordinates in degrees, shape `(N, 4)`, at the outer pixel
        edges `(0.5, 0.5)`, `(naxis1 + 0.5, 0.5)`, `(naxis1 + 0.5, naxis2 + 0.5)`,
        `(0.5, naxis2 + 0.5)` in FITS (1-based) pixel coordinates, applying
        the header's full distortion model.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    headers = exposures["wcs_header"]
    nx = np.asarray(exposures["naxis1"], dtype=np.float64)
    ny = np.asarray(exposures["naxis2"], dtype=np.float64)
    ra = np.empty((len(headers), 4))
    dec = np.empty((len(headers), 4))
    for i, text in enumerate(headers):
        wcs = WCS(fits.Header.fromstring(str(text)))
        x = np.array([0.5, nx[i] + 0.5, nx[i] + 0.5, 0.5])
        y = np.array([0.5, 0.5, ny[i] + 0.5, ny[i] + 0.5])
        ra[i], dec[i] = wcs.all_pix2world(x, y, 1)
    return ra, dec


def ccd_coverage(
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    nside: int,
    nside_render: int,
) -> Coverage:
    """Rasterise CCD polygons and tabulate their coverage of output pixels.

    A fine pixel of `nside_render` belongs to a CCD when its centre lies inside
    the CCD's polygon (great-circle edges), the rule `decasu` and HealSparse use.
    Each output pixel's coverage by a CCD is the fraction of its fine
    sub-pixels that belong to the CCD.

    Parameters
    ----------
    ra, dec
        Polygon vertices in degrees, shape `(N, M)` with `M >= 3`, in order
        around each polygon (either orientation).
    nside
        Output resolution; a power of two.
    nside_render
        Rasterisation resolution; a power of two, `>= nside`, at most `2**29`.

    Returns
    -------
    Coverage
        The sparse CCD-by-pixel coverage table.

    Notes
    -----
    Not differentiable (it is geometry); the reductions over it are.
    """
    if nside_render < nside:
        raise ValueError(f"nside_render={nside_render} must be >= nside={nside}")
    rows = np.arange(np.shape(ra)[0])
    return _coverage(np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64), rows,
                     nside, nside_render, None)


def ccd_coverage_by_region(
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    nside: int,
    nside_render: int,
    nside_region: int = 8,
) -> Iterator[Coverage]:
    """`ccd_coverage` one sky region at a time, so memory is bounded by a region.

    The output pixels are split by their parent pixel at `nside_region`
    (NEST); for each parent touched by any polygon this yields the `Coverage`
    of the output pixels inside it, built from only the polygons that touch
    it. The regions' pixel sets are disjoint and together equal
    `ccd_coverage(...).pixels`; `row` indexes the full input, so per-region
    reductions (`property_maps(cov, exposures)`) take the full exposure
    columns and concatenate into the full-sky result. Peak memory is that of
    the largest region, about `(nside_region_area / survey_area)` of the
    whole-survey table.

    Parameters
    ----------
    ra, dec
        Polygon vertices in degrees, shape `(N, M)`.
    nside, nside_render
        As in `ccd_coverage`.
    nside_region
        Resolution of the regions, `<= nside`; 8 gives 54 deg^2 regions.

    Yields
    ------
    Coverage
        One per region, in increasing NEST order.
    """
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    regions = [
        hpg.query_polygon(nside_region, ra[i], dec[i], nest=True, inclusive=True, fact=64)
        for i in range(ra.shape[0])
    ]
    region = np.concatenate(regions)
    row = np.repeat(np.arange(ra.shape[0]), [r.size for r in regions])
    order = np.argsort(region, kind="stable")
    region, row = region[order], row[order]
    starts = np.flatnonzero(np.r_[True, region[1:] != region[:-1]])
    shift = 2 * (int(nside_render).bit_length() - int(nside_region).bit_length())
    for start, end in zip(starts, np.r_[starts[1:], region.size]):
        pix = int(region[start])
        rows = row[start:end]
        cov = _coverage(ra[rows], dec[rows], rows, nside, nside_render, (pix << shift, (pix + 1) << shift))
        if cov.pixels.size:
            yield cov


def coverage_sum(coverage: Coverage, values: np.ndarray | jax.Array) -> jax.Array:
    """Area-weighted sum of a per-CCD quantity over each output pixel.

    Returns `sum_i a_ip v_i / f_p`, where `a_ip` is the fraction of pixel `p`
    covered by CCD `i` and `f_p` the covered fraction: the mean over the
    covered area of the per-position sum. With `values = 1` it is the mean
    number of exposures. Differentiable in `values`.

    Parameters
    ----------
    coverage
        From `ccd_coverage`.
    values
        Per-CCD values, shape `(N,)`.

    Returns
    -------
    jax.Array
        Shape `(P,)`, aligned with `coverage.pixels`.
    """
    return _segment_sum(coverage, jnp.asarray(values)) / coverage.fracarea


def coverage_mean(
    coverage: Coverage,
    values: np.ndarray | jax.Array,
    *,
    weights: np.ndarray | jax.Array | None = None,
) -> jax.Array:
    """Area- and weight-weighted mean of a per-CCD quantity over each output pixel.

    Returns `sum_i a_ip w_i v_i / sum_i a_ip w_i`. Differentiable in `values`
    and `weights`.

    Parameters
    ----------
    coverage
        From `ccd_coverage`.
    values
        Per-CCD values, shape `(N,)`.
    weights
        Per-CCD weights, shape `(N,)`; uniform when omitted.

    Returns
    -------
    jax.Array
        Shape `(P,)`, aligned with `coverage.pixels`.
    """
    values = jnp.asarray(values)
    w = jnp.ones_like(values) if weights is None else jnp.asarray(weights)
    return _segment_sum(coverage, w * values) / _segment_sum(coverage, w)


def coverage_min(coverage: Coverage, values: np.ndarray | jax.Array) -> jax.Array:
    """Minimum of a per-CCD quantity over the CCDs touching each output pixel, shape `(P,)`."""
    return jax.ops.segment_min(
        jnp.asarray(values)[coverage.row], coverage.index, num_segments=coverage.pixels.size
    )


def coverage_max(coverage: Coverage, values: np.ndarray | jax.Array) -> jax.Array:
    """Maximum of a per-CCD quantity over the CCDs touching each output pixel, shape `(P,)`."""
    return jax.ops.segment_max(
        jnp.asarray(values)[coverage.row], coverage.index, num_segments=coverage.pixels.size
    )


def flux_ivar(
    zeropoint: np.ndarray | jax.Array | float,
    noise_var: np.ndarray | jax.Array | float,
    *,
    psf_fwhm: np.ndarray | jax.Array | float | None = None,
    pixel_scale: np.ndarray | jax.Array | float,
    psf_beta: float | None = None,
    aperture_diameter: float | None = None,
) -> jax.Array:
    """Inverse variance of a point-source flux measured on each CCD, in nanomaggies^-2.

    With `psf_fwhm`, this is the optimal (PSF-weighted) flux of a point source
    in background-limited noise: `1 / (sigma^2 NEA)` with `sigma` the
    per-pixel noise in nanomaggies and `NEA = 1 / int PSF^2` the PSF's
    noise-equivalent area in pixels. For a Gaussian PSF
    `NEA = pi FWHM^2 / (2 ln 2)`, the Legacy Surveys `gausspsfdepth`
    convention; for a Moffat PSF of index `psf_beta`,
    `NEA = pi FWHM^2 (2 beta - 1) / (4 (2^(1/beta) - 1) (beta - 1)^2)`, whose
    wings make it larger, and the depth shallower, at the same FWHM. With `aperture_diameter` instead, NEA is the aperture's area
    in pixels, the fixed-aperture estimator of `decasu` (`maglim`).
    Inverse variances add over exposures, so the coverage sum of this
    quantity is the depth of an optimal stack. Differentiable.

    Parameters
    ----------
    zeropoint
        AB magnitude of one ADU, shape `(N,)`.
    noise_var
        Per-pixel noise variance in ADU^2, shape `(N,)`.
    psf_fwhm
        PSF full width at half maximum in arcsec, shape `(N,)`.
    pixel_scale
        Arcsec per pixel, scalar or shape `(N,)`.
    psf_beta
        Moffat index of the PSF; Gaussian when omitted.
    aperture_diameter
        Aperture diameter in arcsec; use instead of `psf_fwhm`.

    Returns
    -------
    jax.Array
        Shape `(N,)`.
    """
    if (psf_fwhm is None) == (aperture_diameter is None):
        raise ValueError("give exactly one of psf_fwhm and aperture_diameter")
    sigma2 = jnp.asarray(noise_var) * 10.0 ** (-0.8 * (jnp.asarray(zeropoint) - 22.5))
    if psf_fwhm is not None:
        fwhm2 = (jnp.asarray(psf_fwhm) / jnp.asarray(pixel_scale)) ** 2
        if psf_beta is None:
            nea = _FWHM_TO_NEA * fwhm2
        else:
            b = psf_beta
            nea = math.pi * fwhm2 * (2 * b - 1) / (4 * (2 ** (1 / b) - 1) * (b - 1) ** 2)
    else:
        nea = math.pi * (0.5 * aperture_diameter / jnp.asarray(pixel_scale)) ** 2
    return 1.0 / (sigma2 * nea)


def depth_mag(ivar: np.ndarray | jax.Array | float, *, nsigma: float = 5.0) -> jax.Array:
    """AB magnitude of an `nsigma` detection given a flux inverse variance in nanomaggies^-2.

    `m = 22.5 - 2.5 log10(nsigma / sqrt(ivar))`. Differentiable.
    """
    return 22.5 - 2.5 * jnp.log10(nsigma / jnp.sqrt(jnp.asarray(ivar)))


def property_maps(
    coverage: Coverage,
    exposures: Mapping[str, np.ndarray] | ExposureTable,
    *,
    nsigma: float = 5.0,
    psf_beta: float | None = None,
) -> dict[str, jax.Array]:
    """The standard survey-property maps of one band.

    Parameters
    ----------
    coverage
        From `ccd_coverage` on the same rows as `exposures`.
    exposures
        Per-CCD columns `zeropoint`, `noise_var`, `psf_fwhm` (arcsec),
        `pixel_scale` (arcsec), `exptime` (s), `airmass` and `sky_bg`
        (ADU per pixel); an `ExposureTable` with the `psf_fwhm` column, or any
        mapping of column name to array.
    nsigma
        Detection significance of `psfdepth_mag`.
    psf_beta
        Moffat index of the PSF used for the depth; Gaussian when omitted
        (see `flux_ivar`).

    Returns
    -------
    dict
        Arrays of shape `(P,)` aligned with `coverage.pixels`, each a mean over
        the covered part of the pixel:

        - `fracarea`: covered fraction of the pixel.
        - `nexp`: number of exposures.
        - `exptime`: total exposure time, s.
        - `psfdepth`: point-source flux inverse variance of the optimal stack, nanomaggies^-2.
        - `psfdepth_mag`: `nsigma` point-source depth from `psfdepth`, AB mag.
        - `psf_fwhm`, `airmass`, `sky_mag`: means weighted by each CCD's
          per-pixel flux inverse variance; seeing in arcsec, sky brightness
          in AB mag arcsec^-2.
        - `psf_fwhm_min`, `psf_fwhm_max`: best and worst seeing among the
          CCDs touching the pixel, arcsec.
    """
    zp = jnp.asarray(exposures["zeropoint"], dtype=float)
    noise_var = jnp.asarray(exposures["noise_var"], dtype=float)
    fwhm = jnp.asarray(exposures["psf_fwhm"], dtype=float)
    scale = jnp.asarray(exposures["pixel_scale"], dtype=float)
    sky_mag = zp - 2.5 * jnp.log10(jnp.asarray(exposures["sky_bg"], dtype=float) / scale**2)
    pixel_ivar = 10.0 ** (0.8 * (zp - 22.5)) / noise_var
    psfdepth = coverage_sum(
        coverage, flux_ivar(zp, noise_var, psf_fwhm=fwhm, pixel_scale=scale, psf_beta=psf_beta)
    )
    return {
        "fracarea": jnp.asarray(coverage.fracarea),
        "nexp": coverage_sum(coverage, jnp.ones_like(zp)),
        "exptime": coverage_sum(coverage, jnp.asarray(exposures["exptime"], dtype=float)),
        "psfdepth": psfdepth,
        "psfdepth_mag": depth_mag(psfdepth, nsigma=nsigma),
        "psf_fwhm": coverage_mean(coverage, fwhm, weights=pixel_ivar),
        "psf_fwhm_min": coverage_min(coverage, fwhm),
        "psf_fwhm_max": coverage_max(coverage, fwhm),
        "airmass": coverage_mean(
            coverage, jnp.asarray(exposures["airmass"], dtype=float), weights=pixel_ivar
        ),
        "sky_mag": coverage_mean(coverage, sky_mag, weights=pixel_ivar),
    }


def to_healpix(
    pixels: np.ndarray,
    values: np.ndarray | jax.Array,
    nside: int,
    *,
    nest: bool = False,
    fill: float = 0.0,
) -> np.ndarray:
    """Dense full-sky HEALPix map from sparse NEST `(pixels, values)`.

    Returns shape `(12 nside^2,)` in RING ordering unless `nest`, with `fill`
    outside `pixels`.
    """
    values = np.asarray(values)
    out = np.full(12 * nside * nside, fill, dtype=values.dtype)
    out[pixels if nest else hpg.nest_to_ring(nside, pixels)] = values
    return out


def to_healsparse(
    pixels: np.ndarray,
    values: np.ndarray | jax.Array,
    nside: int,
    *,
    nside_coverage: int = 32,
):
    """HealSparse map from sparse NEST `(pixels, values)`."""
    import healsparse

    values = np.asarray(values)
    m = healsparse.HealSparseMap.make_empty(nside_coverage, nside, dtype=values.dtype)
    m[pixels] = values
    return m


def _coverage(
    ra: np.ndarray,
    dec: np.ndarray,
    rows: np.ndarray,
    nside: int,
    nside_render: int,
    clip: tuple[int, int] | None,
) -> Coverage:
    """Coverage of polygons `ra, dec` (input rows `rows`), keeping fine pixels in `clip = [lo, hi)`."""
    shift = 2 * (int(nside_render).bit_length() - int(nside).bit_length())
    row_chunks, parents, counts, unions = [], [], [], []
    for first in range(0, ra.shape[0], _CHUNK):
        row, parent, count, union = _rasterise(
            ra[first : first + _CHUNK], dec[first : first + _CHUNK], nside_render, shift, clip
        )
        row_chunks.append(rows[first + row].astype(np.int32))
        parents.append(parent)
        counts.append(count)
        unions.append(union)
    parent = np.concatenate(parents)
    del parents
    pixels = np.unique(parent)
    index = np.searchsorted(pixels, parent).astype(np.int32 if pixels.size < 2**31 else np.int64)
    del parent
    scale = 2.0**shift  # fine pixels per output pixel
    _, union_parent, union_count = _parent_counts(hpg.pixel_ranges_union(unions), shift)
    fracarea = np.zeros(pixels.size)
    np.add.at(fracarea, np.searchsorted(pixels, union_parent), union_count / scale)
    return Coverage(
        nside=int(nside),
        nside_render=int(nside_render),
        pixels=pixels,
        row=np.concatenate(row_chunks),
        index=index,
        area=(np.concatenate(counts) / scale).astype(np.float32),
        fracarea=fracarea,
    )


def _rasterise(
    ra: np.ndarray, dec: np.ndarray, nside_render: int, shift: int, clip: tuple[int, int] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fine-pixel counts of each polygon per parent pixel, and the union of the polygons' ranges.

    Returns `(row, parent, count)` with one entry per (polygon, parent pixel)
    and the polygons' union as NEST ranges at `nside_render`, restricted to
    fine pixels in `clip` when given.
    """
    per_ccd = [
        hpg.query_polygon(nside_render, ra[i], dec[i], nest=True, return_pixel_ranges=True)
        for i in range(ra.shape[0])
    ]
    if clip is not None:
        per_ccd = [_clip_ranges(r, *clip) for r in per_ccd]
    n_ranges = np.array([r.shape[0] for r in per_ccd], dtype=np.int64)
    rep, parent, count = _parent_counts(np.concatenate(per_ccd), shift)
    if parent.size == 0:  # every polygon of this chunk lies outside `clip`
        return parent, parent, parent, np.empty((0, 2), dtype=np.int64)
    row = np.repeat(np.arange(ra.shape[0], dtype=np.int64), n_ranges)[rep]
    # Within one polygon the ranges are sorted, so (row, parent) pairs come out
    # sorted and duplicates are adjacent.
    starts = np.flatnonzero(np.r_[True, (row[1:] != row[:-1]) | (parent[1:] != parent[:-1])])
    return row[starts], parent[starts], np.add.reduceat(count, starts), hpg.pixel_ranges_union(per_ccd)


def _clip_ranges(ranges: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Intersect sorted NEST ranges with `[lo, hi)`."""
    out = np.clip(ranges, lo, hi)
    return out[out[:, 1] > out[:, 0]]


def _parent_counts(
    ranges: np.ndarray, shift: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split NEST pixel ranges `[lo, hi)` into counts per parent pixel `shift` bits up.

    Returns the range each entry came from, the parent pixel, and the number of
    fine pixels of the range inside that parent, in range order.
    """
    lo = ranges[:, 0].astype(np.int64)
    hi = ranges[:, 1].astype(np.int64)
    first = lo >> shift
    n = ((hi - 1) >> shift) - first + 1
    rep = np.repeat(np.arange(lo.size, dtype=np.int64), n)
    offset = np.arange(rep.size, dtype=np.int64) - np.repeat(np.cumsum(n) - n, n)
    parent = first[rep] + offset
    count = np.minimum(hi[rep], (parent + 1) << shift) - np.maximum(lo[rep], parent << shift)
    return rep, parent, count


def _segment_sum(coverage: Coverage, values: jax.Array) -> jax.Array:
    return jax.ops.segment_sum(
        values[coverage.row] * coverage.area, coverage.index, num_segments=coverage.pixels.size
    )
