"""Real stars for image simulations: Gaia DR3 sources and the survey's own point sources.

A simulated exposure whose stars are the sky's stars, at their positions and magnitudes,
selects PSF stars the way the data do. Gaia DR3 gives positions, proper motions,
magnitudes and colours to G ≈ 21, and keeps resolved pairs as two sources; its
``ruwe`` and ``ipd_frac_multi_peak`` mark the unresolved and marginally resolved
binaries. Fainter than Gaia, the survey's own point-like detections fill in.
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy.spatial import cKDTree

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_EPOCH_MJD = 57388.5  # J2016.0
GAIA_COLUMNS = (
    "source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, "
    "bp_rp, ruwe, ipd_frac_multi_peak, non_single_star, classprob_dsc_combmod_star"
)
# Gaia DR3 G − r_SDSS as a polynomial in x = BP − RP (Riello et al. 2021, Table C.2; 0.0 < x < 4).
_G_MINUS_R = (-0.09837, 0.08592, 0.1907, -0.1701, 0.02263)


def fetch_gaia_dr3(
    ra_min: float, ra_max: float, dec_min: float, dec_max: float, g_max: float = 21.5, strip_deg: float = 0.25
) -> pa.Table:
    """Gaia DR3 sources in an RA/Dec box brighter than ``g_max``, from the ESA archive's TAP service.
    The synchronous service returns at most 50,000 rows, so the box is queried in Dec strips of
    ``strip_deg``; a strip that hits the cap raises."""
    parts = []
    for d0 in np.arange(dec_min, dec_max, strip_deg):
        d1 = min(d0 + strip_deg, dec_max)
        q = (
            f"SELECT {GAIA_COLUMNS} FROM gaiadr3.gaia_source "
            f"WHERE ra BETWEEN {ra_min} AND {ra_max} AND dec >= {d0} AND dec < {d1} "
            f"AND phot_g_mean_mag < {g_max}"
        )
        data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(GAIA_TAP, data=data), timeout=600) as r:
                    t = pacsv.read_csv(io.BytesIO(r.read()))
                break
            except urllib.error.HTTPError:
                if attempt == 5:
                    raise
                time.sleep(20 * (attempt + 1))
        if t.num_rows >= 50_000:
            raise RuntimeError(f"Gaia strip {d0:.2f}-{d1:.2f} hit the 50,000-row cap; use a smaller strip_deg")
        parts.append(t)
    return pa.concat_tables(parts)


def gaia_r_mag(g: np.ndarray, bp_rp: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Survey r magnitude from Gaia G and BP − RP: the Riello et al. (2021) G − r_SDSS relation plus
    ``offset`` (survey r minus SDSS r, fitted on matched stars by :func:`fit_r_offset`). Sources without
    a colour take the median relation at BP − RP = 1."""
    x = np.where(np.isfinite(bp_rp), np.clip(bp_rp, 0.0, 4.0), 1.0)
    g_minus_r = sum(c * x**i for i, c in enumerate(_G_MINUS_R))
    return np.asarray(g, float) - g_minus_r + offset


def propagate(ra, dec, pmra, pmdec, mjd):
    """Positions at ``mjd`` from Gaia's J2016.0 positions and proper motions (mas/yr; missing as 0)."""
    dt = (mjd - GAIA_EPOCH_MJD) / 365.25
    pmra = np.nan_to_num(np.asarray(pmra, float))
    pmdec = np.nan_to_num(np.asarray(pmdec, float))
    dec2 = np.asarray(dec, float) + pmdec * dt / 3.6e6
    ra2 = np.asarray(ra, float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec2))
    return ra2, dec2


def _xyz(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]


def match(ra1, dec1, ra2, dec2, radius_arcsec: float):
    """Nearest neighbour in set 2 of each point of set 1 within ``radius_arcsec``: index (−1 if none), distance [arcsec]."""
    d, i = cKDTree(_xyz(ra2, dec2)).query(_xyz(ra1, dec1), distance_upper_bound=np.radians(radius_arcsec / 3600))
    ok = np.isfinite(d)
    return np.where(ok, i, -1), np.where(ok, np.degrees(d) * 3600, np.inf)


def fit_r_offset(r_gaia: np.ndarray, r_survey: np.ndarray, mag_range=(17.0, 20.0)) -> float:
    """Median survey-minus-Gaia r of matched, unsaturated, well-measured stars."""
    m = np.isfinite(r_gaia) & np.isfinite(r_survey) & (r_gaia > mag_range[0]) & (r_gaia < mag_range[1])
    return float(np.median(r_survey[m] - r_gaia[m]))


def pairs(ra, dec, radius_arcsec: float) -> np.ndarray:
    """A shared ``pair_id`` (the lower index) for each source with another within ``radius_arcsec``; −1 otherwise.
    Groups of three or more take the lowest index of the group."""
    pid = np.full(len(ra), -1, np.int64)
    for i, j in sorted(cKDTree(_xyz(ra, dec)).query_pairs(np.radians(radius_arcsec / 3600))):
        root = pid[i] if pid[i] >= 0 else i
        pid[i] = root
        pid[j] = root if pid[j] < 0 else min(pid[j], root)
    return pid


def star_truth(
    ra: np.ndarray,
    dec: np.ndarray,
    mag_r: np.ndarray,
    *,
    parent_id: np.ndarray | None = None,
    pair_radius_arcsec: float = 2.0,
    first_object_id: int = 1,
    band: str = "cfis_megacam_r",
):
    """Star rows of a `TruthCatalog`: point sources with flux from ``mag_r`` (AB), ``parent_id`` the
    source's catalogue id (Gaia ``source_id``, or −1) and ``pair_id`` shared by stars closer than
    ``pair_radius_arcsec`` (:func:`pairs`), so a resolved binary is two stars marked as one system."""
    from narcissus.contracts import (
        CatalogMetadata,
        EllipticityType,
        MorphType,
        ObjectType,
        Reddening,
        Spin2Convention,
        TruthCatalog,
    )

    n = len(ra)
    pid = pairs(ra, dec, pair_radius_arcsec)
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(band,),
        seed_manifest={"shot_noise": 1001, "background": 2002},
    )
    return TruthCatalog.from_arrays(
        {
            "object_id": np.arange(first_object_id, first_object_id + n, dtype=np.int64),
            "object_type": np.full(n, int(ObjectType.STAR), np.uint8),
            "ra": np.asarray(ra, np.float64),
            "dec": np.asarray(dec, np.float64),
            "z_true": np.zeros(n, np.float32),
            "e1_int": np.zeros(n, np.float32),
            "e2_int": np.zeros(n, np.float32),
            "gamma1": np.zeros(n, np.float32),
            "gamma2": np.zeros(n, np.float32),
            "kappa": np.zeros(n, np.float32),
            "weight": np.ones(n, np.float32),
            "sed_id": np.full(n, -1, np.int32),
            "morph_type": np.full(n, int(MorphType.POINT), np.uint8),
            "hlr": np.full(n, np.nan, np.float32),
            "sersic_n": np.full(n, np.nan, np.float32),
            "bulge_frac": np.zeros(n, np.float32),
            "bulge_hlr": np.full(n, np.nan, np.float32),
            "tomo_bin": np.full(n, -1, np.int16),
            "inj_tier": np.zeros(n, np.uint8),
            "inj_weight": np.ones(n, np.float32),
            "pair_id": np.where(pid >= 0, pid + first_object_id, -1).astype(np.int64),
            "rot_angle": np.zeros(n, np.float32),
            "parent_id": (np.full(n, -1, np.int64) if parent_id is None else np.asarray(parent_id, np.int64)),
            f"flux_{band}": (10 ** (-0.4 * (np.asarray(mag_r, float) - 22.5))).astype(np.float32),
        },
        metadata=meta,
    )


def sky_stars(
    gaia,
    points_ra: np.ndarray,
    points_dec: np.ndarray,
    points_mag: np.ndarray,
    *,
    mjd: float,
    r_offset: float,
    faint_ra: np.ndarray | None = None,
    faint_dec: np.ndarray | None = None,
    faint_mag: np.ndarray | None = None,
    points_mag_range: tuple[float, float] = (20.5, 22.5),
    match_arcsec: float = 1.0,
    min_star_prob: float | None = None,
    use_survey_mag: bool = False,
    survey_mag_min: float = 17.5,
):
    """The sky's stars as (ra, dec, r, parent_id): every Gaia DR3 source (``gaia``, a table from
    :func:`fetch_gaia_dr3`) at epoch ``mjd`` with r from :func:`gaia_r_mag`; the survey's point-like
    detections within ``points_mag_range`` that no Gaia source matches; and, optionally, a model
    population (``faint_*``) fainter than the top of that range.

    When ``min_star_prob`` is set and ``gaia`` carries ``classprob_dsc_combmod_star``, Gaia sources
    below that probability are dropped unless they belong to a resolved pair within 2″. When
    ``use_survey_mag`` is true, matched Gaia sources fainter than ``survey_mag_min`` take the
    survey's own ``points_mag``, avoiding Gaia DR3's faint-end BP − RP magnitude bias."""
    g = gaia.to_pandas() if hasattr(gaia, "to_pandas") else gaia
    ra_g, dec_g = propagate(g["ra"], g["dec"], g["pmra"], g["pmdec"], mjd)
    r_g = gaia_r_mag(np.asarray(g["phot_g_mean_mag"]), np.asarray(g["bp_rp"]), r_offset)
    sid = np.asarray(g["source_id"], np.int64)
    if min_star_prob is not None and "classprob_dsc_combmod_star" in g:
        prob = np.asarray(g["classprob_dsc_combmod_star"], float)
        in_pair = pairs(ra_g, dec_g, 2.0) >= 0
        good_g = np.isnan(prob) | (prob >= float(min_star_prob)) | in_pair
        ra_g, dec_g, r_g, sid = ra_g[good_g], dec_g[good_g], r_g[good_g], sid[good_g]
    if use_survey_mag and len(points_ra) > 0 and len(ra_g) > 0:
        g2p, _ = match(ra_g, dec_g, points_ra, points_dec, match_arcsec)
        ok_m = (g2p >= 0) & (points_mag[np.maximum(g2p, 0)] >= float(survey_mag_min))
        r_g = np.where(ok_m, points_mag[np.maximum(g2p, 0)], r_g)
    idx, _ = match(points_ra, points_dec, ra_g, dec_g, match_arcsec)
    keep = (idx < 0) & (points_mag >= points_mag_range[0]) & (points_mag < points_mag_range[1])
    ra = [ra_g, points_ra[keep]]
    dec = [dec_g, points_dec[keep]]
    mag = [r_g, points_mag[keep]]
    pid = [sid, np.full(keep.sum(), -1, np.int64)]
    if faint_ra is not None:
        f = faint_mag >= points_mag_range[1]
        ra.append(faint_ra[f])
        dec.append(faint_dec[f])
        mag.append(faint_mag[f])
        pid.append(np.full(f.sum(), -1, np.int64))
    return np.concatenate(ra), np.concatenate(dec), np.concatenate(mag), np.concatenate(pid)
