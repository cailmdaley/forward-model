"""PSF averaged over an object's spectrum, with wavelength-dependent seeing and DCR.

The monochromatic PSF is a Moffat (or Gaussian) whose width scales as
``FWHM(lam) = fwhm_ref * (lam / lam_ref)**seeing_alpha`` and whose centroid moves
toward the zenith by the differential chromatic refraction ``R(lam) - R(lam_ref)``.

`sed_photon_weights` reduces a spectrum and a bandpass to a few wavelengths and photon
weights; `sed_weighted_psf` sums the monochromatic profiles into one achromatic
``galsim.GSObject``, which every renderer in `narcissus.images` accepts (a GalSim
chromatic object would need its spectrum and bandpass at draw time);
`chromatic_psf_moments` gives the same PSF's unweighted moments in closed form.

Refraction comes from ``galsim.dcr``. Not differentiable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "load_bandpass",
    "sed_photon_weights",
    "ChromaticPsfMoments",
    "chromatic_psf_moments",
    "sed_weighted_psf",
]


def load_bandpass(
    band: str | tuple[np.ndarray, np.ndarray], *, min_rel_response: float = 1e-3
) -> tuple[np.ndarray, np.ndarray]:
    """Return a bandpass as ``(wavelength_nm, throughput)``, trimmed to its support.

    Parameters
    ----------
    band : str or tuple of (np.ndarray, np.ndarray)
        Name in :func:`narcissus.galaxies.population.bandpass_names`, or a custom
        ``(wavelength_nm, throughput)`` pair with increasing wavelengths.
    min_rel_response : float, optional
        Drop the wings where the throughput stays below this fraction of its peak.
    """
    if isinstance(band, str):
        from narcissus.galaxies.population import _bandpass

        wave_a, trans = _bandpass(band)
        lam = np.asarray(wave_a, dtype=np.float64) / 10.0
    else:
        lam, trans = band
    lam = np.asarray(lam, dtype=np.float64)
    trans = np.maximum(np.asarray(trans, dtype=np.float64), 0.0)
    support = np.flatnonzero(trans >= min_rel_response * trans.max())
    keep = slice(support[0], support[-1] + 1)
    return lam[keep], trans[keep]


def sed_photon_weights(
    wave_nm: np.ndarray,
    sed_flam: np.ndarray,
    bandpass: str | tuple[np.ndarray, np.ndarray],
    *,
    n_lam: int = 25,
    redshift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a spectrum seen through a bandpass to ``n_lam`` wavelengths and photon weights.

    The band is cut into ``n_lam`` equal bins. Each bin's weight is its integrated photon
    rate ``lam * f_lam(lam / (1 + z)) * T(lam)``, and its node is the photon-weighted mean
    wavelength in the bin, so emission lines and filter edges narrower than a bin keep
    their flux and the effective wavelength is exact.

    Parameters
    ----------
    wave_nm, sed_flam : np.ndarray
        Rest-frame wavelengths [nm], increasing, and flux density per unit wavelength in
        any linear units, shape ``(L,)``.
    bandpass : str or tuple of (np.ndarray, np.ndarray)
        As in :func:`load_bandpass`.
    n_lam : int, optional
        Number of wavelength bins.
    redshift : float, optional
        Source redshift.

    Returns
    -------
    lam_nm, weights : np.ndarray
        Node wavelengths [nm] and photon weights summing to 1, shape ``(n_lam,)``.
    """
    bp_lam, bp_trans = load_bandpass(bandpass)
    wave = np.asarray(wave_nm, dtype=np.float64) * (1.0 + redshift)
    edges = np.linspace(bp_lam[0], bp_lam[-1], n_lam + 1)
    in_band = wave[(wave > bp_lam[0]) & (wave < bp_lam[-1])]
    uniform = np.linspace(bp_lam[0], bp_lam[-1], 257)
    grid = np.unique(np.concatenate([edges, bp_lam, in_band, uniform]))
    flux = np.interp(grid, wave, np.asarray(sed_flam, dtype=np.float64), left=0.0, right=0.0)
    rate = grid * np.maximum(flux, 0.0) * np.interp(grid, bp_lam, bp_trans)

    # Zeroth and first moments of the piecewise-linear photon rate on each grid segment.
    x0, x1, p0, p1 = grid[:-1], grid[1:], rate[:-1], rate[1:]
    seg = 0.5 * (p0 + p1) * (x1 - x0)
    seg_lam = (x1 - x0) / 6.0 * (x0 * (2.0 * p0 + p1) + x1 * (p0 + 2.0 * p1))
    bin_of = np.searchsorted(edges, 0.5 * (x0 + x1)) - 1
    counts = np.bincount(bin_of, seg, minlength=n_lam)
    counts_lam = np.bincount(bin_of, seg_lam, minlength=n_lam)
    if counts.sum() <= 0.0:
        raise ValueError("the spectrum has no flux inside the bandpass")

    lam_nodes = 0.5 * (edges[:-1] + edges[1:])
    filled = counts > 0.0
    lam_nodes[filled] = counts_lam[filled] / counts[filled]
    return lam_nodes, counts / counts.sum()


def _dcr_shift_arcsec(
    lam_nm: np.ndarray, lam_ref_nm: float, zenith_deg: float, **air: float
) -> np.ndarray:
    """Shift toward the zenith [arcsec] of light at ``lam_nm`` relative to ``lam_ref_nm``."""
    import galsim

    def refraction(lam):
        angle = galsim.dcr.get_refraction(lam, zenith_deg * galsim.degrees, **air)
        return angle * (galsim.radians / galsim.arcsec)

    return refraction(np.asarray(lam_nm, dtype=np.float64)) - refraction(lam_ref_nm)


@dataclass(frozen=True)
class ChromaticPsfMoments:
    """Unweighted second moments of a spectrum-averaged PSF.

    Attributes
    ----------
    lam_eff_nm : float
        Photon-weighted mean wavelength [nm].
    seeing_t_rel : float
        Trace from seeing alone, relative to the PSF at the reference wavelength.
    dcr_mean_arcsec : float
        Mean DCR shift toward the zenith relative to the reference wavelength [arcsec].
    dcr_var_arcsec2 : float
        Variance of the DCR shift over the spectrum [arcsec^2].
    total_t_rel : float
        Trace from seeing and DCR, relative to the PSF at the reference wavelength.
    dcr_g1, dcr_g2 : float
        Ellipticity ``(1 - q) / (1 + q)`` from DCR, in the sky frame ``(+west, +north)``.
    """

    lam_eff_nm: float
    seeing_t_rel: float
    dcr_mean_arcsec: float
    dcr_var_arcsec2: float
    total_t_rel: float
    dcr_g1: float
    dcr_g2: float


def chromatic_psf_moments(
    lam_nm: np.ndarray,
    photon_weights: np.ndarray,
    *,
    fwhm_ref_arcsec: float,
    lam_ref_nm: float,
    psf_beta: float | None = 3.5,
    seeing_alpha: float = -0.2,
    zenith_deg: float = 0.0,
    parallactic_angles_rad: float | Sequence[float] | np.ndarray = 0.0,
    pressure_kpa: float = 69.328,
    temp_k: float = 293.15,
    h2o_pressure_kpa: float = 1.067,
) -> ChromaticPsfMoments:
    """Unweighted moments of the PSF that :func:`sed_weighted_psf` builds, in closed form.

    Takes the same parameters. ``psf_beta`` must exceed 2, below which a Moffat has no
    second moment. Averaging over several parallactic angles reduces the ellipticity and
    keeps the DCR broadening.
    """
    lam = np.asarray(lam_nm, dtype=np.float64)
    w = np.asarray(photon_weights, dtype=np.float64)
    shift = _dcr_shift_arcsec(
        lam,
        lam_ref_nm,
        zenith_deg,
        pressure=pressure_kpa,
        temperature=temp_k,
        H2O_pressure=h2o_pressure_kpa,
    )
    if psf_beta is None:
        t_ref = fwhm_ref_arcsec**2 / (4.0 * np.log(2.0))
    elif psf_beta > 2.0:
        t_ref = fwhm_ref_arcsec**2 / (4.0 * (2.0 ** (1.0 / psf_beta) - 1.0) * (psf_beta - 2.0))
    else:
        raise ValueError(f"a Moffat has no second moment for psf_beta <= 2, got {psf_beta}")

    seeing_t_rel = np.sum(w * (lam / lam_ref_nm) ** (2.0 * seeing_alpha))
    mean = np.sum(w * shift)
    var = np.sum(w * (shift - mean) ** 2)
    trace = seeing_t_rel * t_ref + var

    # The zenith lies along (-sin q, cos q) in (+west, +north).
    angles = np.atleast_1d(parallactic_angles_rad)
    m_plus = -var * np.mean(np.cos(2.0 * angles))
    m_cross = -var * np.mean(np.sin(2.0 * angles))
    denom = trace + np.sqrt(trace**2 - m_plus**2 - m_cross**2)
    return ChromaticPsfMoments(
        lam_eff_nm=float(np.sum(w * lam)),
        seeing_t_rel=float(seeing_t_rel),
        dcr_mean_arcsec=float(mean),
        dcr_var_arcsec2=float(var),
        total_t_rel=float(trace / t_ref),
        dcr_g1=float(m_plus / denom),
        dcr_g2=float(m_cross / denom),
    )


def sed_weighted_psf(
    lam_nm: np.ndarray,
    photon_weights: np.ndarray,
    *,
    fwhm_ref_arcsec: float,
    lam_ref_nm: float,
    psf_beta: float | None = 3.5,
    seeing_alpha: float = -0.2,
    zenith_deg: float = 0.0,
    parallactic_angles_rad: float | Sequence[float] | np.ndarray = 0.0,
    subtract_mean_dcr: bool = False,
    pressure_kpa: float = 69.328,
    temp_k: float = 293.15,
    h2o_pressure_kpa: float = 1.067,
) -> Any:
    """PSF of an object with the given photon weights, as a unit-flux ``galsim.GSObject``.

    Parameters
    ----------
    lam_nm, photon_weights : np.ndarray
        Wavelengths [nm] and photon weights summing to 1, from :func:`sed_photon_weights`.
    fwhm_ref_arcsec, lam_ref_nm : float
        Monochromatic FWHM [arcsec] at the reference wavelength [nm].
    psf_beta : float or None, optional
        Moffat slope, or ``None`` for a Gaussian.
    seeing_alpha : float, optional
        Exponent of the FWHM with wavelength (-0.2 for Kolmogorov turbulence).
    zenith_deg : float, optional
        Zenith angle [deg].
    parallactic_angles_rad : float or sequence of float, optional
        Parallactic angle [rad], North through East. Several angles give the equal-weight
        average over exposures.
    subtract_mean_dcr : bool, optional
        Centre the PSF on its own photon-weighted mean DCR shift. By default the shift
        relative to ``lam_ref_nm`` stays, so components of one object with different
        colours are displaced from each other.
    pressure_kpa, temp_k, h2o_pressure_kpa : float, optional
        Air pressure, temperature and water-vapour pressure at the telescope (GalSim's
        defaults).
    """
    import galsim

    lam = np.asarray(lam_nm, dtype=np.float64)
    w = np.asarray(photon_weights, dtype=np.float64)
    shift = _dcr_shift_arcsec(
        lam,
        lam_ref_nm,
        zenith_deg,
        pressure=pressure_kpa,
        temperature=temp_k,
        H2O_pressure=h2o_pressure_kpa,
    )
    if subtract_mean_dcr:
        shift = shift - np.sum(w * shift)
    angles = np.atleast_1d(parallactic_angles_rad)

    parts = []
    for fwhm, flux, s in zip(
        fwhm_ref_arcsec * (lam / lam_ref_nm) ** seeing_alpha, w / angles.size, shift
    ):
        if flux == 0.0:
            continue
        profile = (
            galsim.Gaussian(fwhm=fwhm, flux=flux)
            if psf_beta is None
            else galsim.Moffat(beta=psf_beta, fwhm=fwhm, flux=flux)
        )
        parts += [profile.shift(-s * np.sin(q), s * np.cos(q)) for q in angles]
    return galsim.Add(parts)
