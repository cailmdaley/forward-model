"""Euclid MER/VIS morphology conversion and source classification helpers.

Translates Euclid MER SourceXtractor++ Sérsic fits into the circularised
half-light radius and shear-type ellipticity conventions of
`narcissus.galaxies.population`, and maps MER point-like / extended / spurious
probabilities and flags into discrete source classes aligned with
`narcissus.contracts.ObjectType`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from narcissus.contracts.truth import ObjectType, Spin2Convention
from narcissus.galaxies.population import SersicMorphology, sersic_morphology

__all__ = [
    "VIS_PIXEL_SCALE",
    "euclid_sersic_morphology",
    "classify_euclid_sources",
]

# Nominal ESA Euclid VIS plate scale in arcsec/pixel.
VIS_PIXEL_SCALE: float = 0.10


def euclid_sersic_morphology(
    radius_arcsec: np.ndarray,
    axis_ratio: np.ndarray,
    sersic_n: np.ndarray,
    *,
    pa_deg: np.ndarray | None = None,
    pa_convention: Literal["ccw_from_x", "east_of_north"] = "ccw_from_x",
    spin2: Spin2Convention = Spin2Convention.IAU,
    flux_radius_pix: np.ndarray | None = None,
    kron_radius_pix: np.ndarray | None = None,
    pixel_scale: float = VIS_PIXEL_SCALE,
    hlr_range: tuple[float, float] = (0.02, 10.0),
    q_min: float = 0.05,
    sersic_range: tuple[float, float] = (0.29, 8.05),
) -> SersicMorphology:
    """Convert Euclid MER VIS Sérsic fit arrays to `population` conventions.

    Thin wrapper around `narcissus.galaxies.population.sersic_morphology` with
    the Euclid VIS plate scale (0.10 arcsec/pixel) and SourceXtractor++ fit
    validity bounds (``0.02 < r_maj < 10.0`` arcsec, ``q > 0.05``,
    ``0.29 <= n <= 8.05``).

    Parameters
    ----------
    radius_arcsec
        VIS Sérsic semi-major half-light radius in arcsec, shape ``(N,)``.
    axis_ratio
        VIS Sérsic axis ratio ``q = b / a``, shape ``(N,)``.
    sersic_n
        VIS Sérsic index ``n``, shape ``(N,)``.
    pa_deg
        Optional Sérsic position angle in degrees, shape ``(N,)``.
    pa_convention
        Definition of `pa_deg`: ``"ccw_from_x"`` or ``"east_of_north"``.
    spin2
        Spin-2 sign convention for ``(e1, e2)``.
    flux_radius_pix, kron_radius_pix
        Optional MER circular flux radius and Kron radius in VIS pixels, shape ``(N,)``.
    pixel_scale
        VIS pixel scale in arcsec/pixel (default ``0.10``).
    hlr_range, q_min, sersic_range
        Validity bounds passed to `sersic_morphology`.

    Returns
    -------
    SersicMorphology
        Circularised half-light radius, shear-type ellipticity, Sérsic index,
        optional aperture radius and concentration, and validity mask.
    """
    return sersic_morphology(
        radius_arcsec,
        axis_ratio,
        sersic_n,
        pa_deg=pa_deg,
        pa_convention=pa_convention,
        spin2=spin2,
        flux_radius_pix=flux_radius_pix,
        kron_radius_pix=kron_radius_pix,
        pixel_scale=pixel_scale,
        hlr_range=hlr_range,
        q_min=q_min,
        sersic_range=sersic_range,
    )


def classify_euclid_sources(
    point_like_prob: np.ndarray,
    extended_prob: np.ndarray,
    point_like_flag: np.ndarray,
    extended_flag: np.ndarray,
    spurious_flag: np.ndarray,
    *,
    star_prob_min: float = 0.8,
    galaxy_point_prob_max: float = 0.2,
    galaxy_ext_prob_min: float = 0.8,
) -> np.ndarray:
    """Classify Euclid MER sources into discrete morphology classes.

    Spurious objects take precedence over point-like flags/probabilities, which
    take precedence over extended flags/probabilities.

    Parameters
    ----------
    point_like_prob, extended_prob
        MER point-like and extended probabilities in ``[0, 1]``, shape ``(N,)``.
    point_like_flag, extended_flag, spurious_flag
        MER integer/boolean flags (non-zero `spurious_flag` marks artefacts;
        ``1`` marks confident point-like or extended sources), shape ``(N,)``.
    star_prob_min
        Minimum `point_like_prob` for a point source when `point_like_flag != 1`.
    galaxy_point_prob_max
        Maximum `point_like_prob` for an extended galaxy when flags are unset.
    galaxy_ext_prob_min
        Minimum `extended_prob` for an extended galaxy when flags are unset.

    Returns
    -------
    np.ndarray
        ``int8`` class array of shape ``(N,)``:
        ``-1`` spurious, ``0`` extended galaxy (`ObjectType.GALAXY`),
        ``1`` point source (`ObjectType.STAR`), ``2`` ambiguous.
    """
    plp = np.asarray(point_like_prob, dtype=np.float64)
    extp = np.asarray(extended_prob, dtype=np.float64)
    plf = np.nan_to_num(np.asarray(point_like_flag, dtype=np.float64), nan=0.0).astype(np.int32)
    extf = np.nan_to_num(np.asarray(extended_flag, dtype=np.float64), nan=0.0).astype(np.int32)
    spur = np.nan_to_num(np.asarray(spurious_flag, dtype=np.float64), nan=0.0).astype(np.int32)

    cls = np.full(plp.shape[0], 2, dtype=np.int8)
    is_spur = spur != 0
    is_star = (~is_spur) & ((plf == 1) | (plp >= float(star_prob_min)))
    is_gal = (~is_spur) & (~is_star) & (
        (extf == 1)
        | (plp <= float(galaxy_point_prob_max))
        | (extp >= float(galaxy_ext_prob_min))
    )
    cls[is_gal] = np.int8(int(ObjectType.GALAXY))
    cls[is_star] = np.int8(int(ObjectType.STAR))
    cls[is_spur] = np.int8(-1)
    return cls
