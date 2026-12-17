"""Unit tests for `narcissus.survey.surveys.stars` (Gaia + survey point-source truth stars)."""

from __future__ import annotations

import numpy as np

from narcissus.survey.surveys import stars


def test_sky_stars_filters_gaia_galaxies_keeps_binaries_and_uses_survey_mag():
    # 0: isolated bright star; 1 & 2: resolved binary pair (1" apart, one low star prob);
    # 3: isolated Gaia galaxy (low star prob -> dropped); 4: faint star biased bright in Gaia r
    gaia = {
        name: np.array(column)
        for name, column in dict(
            source_id=[10, 11, 12, 13, 14],
            ra=[150.00, 150.01, 150.01 + 1.0 / 3600.0, 150.02, 150.03],
            dec=[30.00, 30.00, 30.00, 30.00, 30.00],
            pmra=[0.0] * 5,
            pmdec=[0.0] * 5,
            phot_g_mean_mag=[16.5, 19.0, 19.5, 20.5, 20.4],
            bp_rp=[1.0] * 5,
            classprob_dsc_combmod_star=[0.99, 0.95, 0.20, 0.10, 0.90],
        ).items()
    }
    # Survey point sources: matches 0 (brighter than survey_mag_min=17.5), matches 4 (true r=20.7),
    # plus an unmatched faint star at 21.5
    pts_ra = np.array([150.00, 150.03, 150.04])
    pts_dec = np.array([30.00, 30.00, 30.00])
    pts_mag = np.array([17.0, 20.7, 21.5])

    ra, dec, mag, pid = stars.sky_stars(
        gaia,
        pts_ra,
        pts_dec,
        pts_mag,
        mjd=stars.GAIA_EPOCH_MJD,
        r_offset=0.0,
        min_star_prob=0.5,
        use_survey_mag=True,
        survey_mag_min=17.5,
    )
    # Isolated low-prob source 13 dropped; binary member 12 kept; unmatched survey star (-1) added.
    assert set(pid.tolist()) == {10, 11, 12, 14, -1}
    # Bright saturated source 10 (<17.5) keeps Gaia mag; faint matched source 14 takes survey mag 20.7.
    m10 = mag[pid == 10][0]
    m14 = mag[pid == 14][0]
    assert np.isclose(m10, stars.gaia_r_mag(np.array([16.5]), np.array([1.0]))[0])
    assert np.isclose(m14, 20.7)

    tc = stars.star_truth(ra, dec, mag, parent_id=pid, pair_radius_arcsec=2.0)
    assert len(tc) == 5
    # Binary pair 11 and 12 share the same pair_id >= 0
    p11 = tc["pair_id"][tc["parent_id"] == 11][0]
    p12 = tc["pair_id"][tc["parent_id"] == 12][0]
    assert p11 >= 0 and p11 == p12
