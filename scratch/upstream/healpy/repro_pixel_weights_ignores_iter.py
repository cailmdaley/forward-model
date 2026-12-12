"""Minimal standalone reproducer for healpy.map2alm silently ignoring `iter` with `use_pixel_weights=True`.

In `healpy/src/_sphtools.pyx`, when `pixel_weights_filename is not None`, healpy hardcodes
`niter = 0` without warning or documenting it in `map2alm`'s docstring (whose default is
`iter=3`). Explicitly passing `iter=0`, `iter=1`, and `iter=3` with `use_pixel_weights=True`
returns bit-identical arrays with zero warnings, leaving ~1e-4 relative RMS quadrature error
(concentrated near the poles) at nside=128, lmax=256.
"""

from __future__ import annotations

import os
import warnings

import healpy as hp
import numpy as np


def main() -> None:
    print(f"healpy={hp.__version__}")
    datapath = os.environ.get("HEALPY_DATAPATH")
    print(f"HEALPY_DATAPATH={datapath}")

    nside = 128
    lmax = 2 * nside
    rng = np.random.default_rng(7)
    nalm = hp.Alm.getsize(lmax)
    alm_true = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)) / np.sqrt(2.0)
    alm_true[: lmax + 1] = alm_true[: lmax + 1].real
    # Smooth cosmological-like falloff C_l ~ (l + 10)^-2
    ell, _ = hp.Alm.getlm(lmax)
    alm_true *= (ell + 10.0) ** (-1.0)

    m = hp.alm2map(alm_true, nside, lmax=lmax, pol=False)

    alms_pw = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for niter in (0, 1, 3):
            alms_pw[niter] = hp.map2alm(
                m, lmax=lmax, pol=False, iter=niter, use_pixel_weights=True, datapath=datapath
            )
    non_dep_warns = [w for w in caught if not issubclass(w.category, DeprecationWarning)]
    print(f"Non-deprecation warnings emitted: {len(non_dep_warns)}")

    norm_true = float(np.linalg.norm(alm_true))
    for niter in (0, 1, 3):
        rel_err = float(np.linalg.norm(alms_pw[niter] - alm_true)) / norm_true
        diff_vs_0 = float(np.max(np.abs(alms_pw[niter] - alms_pw[0])))
        print(
            f"use_pixel_weights=True,  iter={niter}: "
            f"rel_L2_err={rel_err:.3e}, max|alm - alm(iter=0)|={diff_vs_0:.3e}"
        )

    # Compare with uniform weights iter=3 (which actually iterates)
    alm_unif3 = hp.map2alm(m, lmax=lmax, pol=False, iter=3, use_pixel_weights=False)
    rel_err_u3 = float(np.linalg.norm(alm_unif3 - alm_true)) / norm_true
    print(f"use_pixel_weights=False, iter=3: rel_L2_err={rel_err_u3:.3e}")


if __name__ == "__main__":
    main()
