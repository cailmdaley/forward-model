"""GPU draw of narcissus.galaxies.clustering (skipped without a GPU)."""

from __future__ import annotations

import ducc0
import jax
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.galaxies import clustering

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(not any(d.platform == "gpu" for d in jax.devices()), reason="needs a GPU")


def test_gpu_draw_follows_expected_counts():
    nside = 64
    npix = 12 * nside * nside
    shells = theory.linear_windows(np.linspace(0.0, 1.2, 6))
    rng = np.random.default_rng(0)
    deltas = rng.gamma(4.0, 0.25, size=(len(shells), npix)) - 1.0
    z = np.linspace(0.0, 1.3, 120)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.25) ** 2)
    cat = clustering.sample_galaxies(deltas, shells, z, nz, 0.3, jax.random.key(2), bias=1.4, device=jax.devices("gpu")[0])
    lam = np.asarray(clustering.expected_counts(deltas, shells, z, nz, 0.3, bias=1.4))
    assert np.all(np.abs(cat.shell_counts - lam.sum(1)) < 5 * np.sqrt(lam.sum(1)))
    pix = ducc0.healpix.Healpix_Base(nside, "RING").ang2pix(np.column_stack([np.radians(90.0 - cat.dec), np.radians(cat.ra)]))
    counts = np.bincount(pix + cat.shell * npix, minlength=lam.size)
    # Poisson: the residual variance per pixel equals the expectation
    pos = lam.ravel() > 0
    assert np.all(counts[~pos] == 0)
    chi2 = np.mean((counts[pos] - lam.ravel()[pos]) ** 2 / lam.ravel()[pos])
    assert abs(chi2 - 1.0) < 0.05
    for s, sh in enumerate(shells):
        z_s = cat.z[cat.shell == s]
        assert z_s.min() >= float(sh.za[0]) and z_s.max() <= float(sh.za[-1])
