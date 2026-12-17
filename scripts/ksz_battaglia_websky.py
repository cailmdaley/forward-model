"""Does the Battaglia et al. (2016) gas profile reproduce the shape of Websky's halo kSZ spectrum?

`validate_ksz_velocity_variance.py` (part D) paints kSZ with the Schneider et al. (2025) gas on a
Websky-like lightcone and finds 0.70 of Websky's halo kSZ at l = 2000 and 0.48 at l = 3000, while its
painted map agrees with the analytic one-halo term. This script evaluates the same one-halo term
(Tinker et al. 2008 halos, M_200c > 1e13 Msun and theta_200c > 0.5 arcmin, 20 shells in 0.05 < z < 4.55,
linear velocity variance, profile truncated at 10 R_200c) with the Battaglia et al. (2016) AGN-feedback
density profile that XGPaint's `BattagliaTauProfile` implements, and reports its ratio to Websky.

    python scripts/ksz_battaglia_websky.py

Reads the S25 one-halo curve and the Websky values from `results/ksz_velocity_variance.json`; writes
`results/ksz_battaglia_websky.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.special import j0

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

ROOT = Path(__file__).resolve().parents[1]
COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
T_CMB_UK = bfy.T_CMB_UK
C_KMS = theory.C_KMS
SIGMA_T = 6.6524587321e-29  # m^2
M_P = 1.67262192e-27  # kg
MSUN_KG = 1.98847e30
MPC_M = 3.085677581491367e22
X_H = 0.76
MU_E = 2 * X_H / (X_H + 1) + 4 * (1 - X_H) / (2 * (1 + X_H))  # gas mass per electron, in m_p (as XGPaint)

_T08_DELTA = np.array([200, 300, 400, 600, 800, 1200, 1600, 2400, 3200], dtype=float)
_T08_A = np.array([0.186, 0.200, 0.212, 0.218, 0.248, 0.255, 0.260, 0.260, 0.260])
_T08_a = np.array([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.30, 2.53, 2.66])
_T08_b = np.array([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41])
_T08_c = np.array([1.19, 1.27, 1.34, 1.45, 1.58, 1.80, 1.97, 2.24, 2.44])


def tinker08_dndlog10M_200c(M, z):
    """Tinker et al. (2008) `dn/dlog10 M_200c` (comoving Mpc^-3), as `validate_ksz_velocity_variance.py`."""
    k = np.geomspace(1e-5, 1e2, 2048)
    pk = np.asarray(theory.linear_matter_power(COSMO, jnp.asarray(k), jnp.array([z]))[0])
    rho_m0 = COSMO.omega_m * bfy._RHO_CRIT0_H2 * COSMO.h**2
    kr = ((3.0 * M / (4.0 * math.pi * rho_m0)) ** (1 / 3))[:, None] * k[None]
    w = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr, 1e-12) ** 3)
    sig2 = np.trapezoid(k**3 * pk * w**2, np.log(k), axis=-1) / (2.0 * math.pi**2)
    dlnsig_inv = -np.gradient(0.5 * np.log(sig2), np.log(M))
    ez = float(theory.hubble_e(COSMO, jnp.array(z)))
    delta_m = np.clip(200.0 / (COSMO.omega_m * (1.0 + z) ** 3 / ez**2), 200.0, 3200.0)
    ld, tab = math.log10(delta_m), np.log10(_T08_DELTA)
    alpha = 10.0 ** (-((0.75 / math.log10(delta_m / 75.0)) ** 1.2))
    A = np.interp(ld, tab, _T08_A) * (1.0 + z) ** -0.14
    a = np.interp(ld, tab, _T08_a) * (1.0 + z) ** -0.06
    b = np.interp(ld, tab, _T08_b) * (1.0 + z) ** (-alpha)
    c = np.interp(ld, tab, _T08_c)
    f = A * ((np.sqrt(sig2) / b) ** (-a) + 1.0) * np.exp(-c / sig2)
    return f * rho_m0 / M * dlnsig_inv * math.log(10.0)


def b16_shape(x, M, z):
    """Battaglia et al. (2016) AGN gas density over `rho_crit(z)` at `x = r / R_200c` (XGPaint's parameters)."""
    m, zp = M / 1e14, 1 + z
    rho0 = 4e3 * m**0.29 * zp**-0.66
    alpha = 0.88 * m**-0.03 * zp**0.19
    beta = 3.83 * m**0.04 * zp**-0.025
    xb = x / 0.5
    return rho0 * xb**-0.2 * (1 + xb**alpha) ** (-(beta - 0.2) / alpha)


def b16_tau(R_over_R200, M, z, f_b):
    """Projected optical depth at `R / R_200c`, integrating the B16 density along the line of sight to 10 R_200c."""
    rho_c = bfy._RHO_CRIT0_H2 * COSMO.h**2 * float(theory.hubble_e(COSMO, jnp.array(z))) ** 2  # Msun / Mpc^3, physical
    R200_phys = float(bfy.r200c(COSMO, jnp.asarray(M), jnp.asarray(z))) / (1 + z)
    y = np.geomspace(1e-4, 10.0, 600)
    r = np.sqrt(y[None] ** 2 + R_over_R200[:, None] ** 2)
    los = 2 * np.trapezoid(b16_shape(r, M, z) * (r <= 10.0) * y[None], np.log(y), axis=-1)
    sigma_gas = f_b * rho_c * R200_phys * los  # Msun / Mpc^2, physical
    return SIGMA_T * sigma_gas * MSUN_KG / MPC_M**2 / (MU_E * M_P)


def gas_fraction(M, z):
    """`M_gas(< R_200c) / M_200c` of the B16 profile without an `f_b` factor: `3 int x^2 shape dx / 200`."""
    x = np.geomspace(1e-4, 1.0, 2000)
    return 3 * np.trapezoid(x**3 * b16_shape(x, M, z), np.log(x)) / 200.0


def main():
    ref = json.load(open(ROOT / "results" / "ksz_velocity_variance.json"))["websky_comparison"]
    ell = np.array(ref["ell_hm"])
    s25 = np.array(ref["hm_1h_m1e13_uK2"])
    pref = (T_CMB_UK / C_KMS) ** 2 / (4.0 * math.pi)
    f_b = COSMO.omega_b / COSMO.omega_m
    z_edges = np.geomspace(0.05, 4.55, 21)
    logM = np.linspace(12.0, 15.8, 120)
    M = 10.0**logM
    X = np.geomspace(1e-3, 10.0, 200)  # R / R_200c
    cl = np.zeros(ell.size)
    for z0, z1 in zip(z_edges[:-1], z_edges[1:]):
        zm = 0.5 * (z0 + z1)
        chi0, chi1, chim = np.asarray(theory.comoving_distance(COSMO, jnp.array([z0, z1, zm])))
        dV = 4.0 * math.pi / 3.0 * (chi1**3 - chi0**3)
        dn = tinker08_dndlog10M_200c(M, zm)
        R200 = np.asarray(bfy.r200c(COSMO, jnp.asarray(M), jnp.array(zm)))  # comoving
        sel = (M >= 1e13) & (R200 / chim * 180 / math.pi * 60 > 0.5)
        sig_v = float(bfy.linear_velocity_rms(COSMO, zm))
        for i in np.flatnonzero(sel):
            tau = b16_tau(X, M[i], zm, f_b)
            r = X * R200[i]
            u = 2 * math.pi / chim**2 * np.trapezoid(tau[None] * j0(ell[:, None] * r[None] / chim) * r[None] ** 2,
                                                       np.log(r), axis=-1)
            cl += pref * dV * sig_v**2 * dn[i] * u**2 * (logM[1] - logM[0]) * (0.5 if i in (0, M.size - 1) else 1.0)
    dl = ell * (ell + 1) / (2 * math.pi) * cl
    ws = {int(k): v["halo_uK2"] for k, v in ref["websky_dl"].items()}
    out = {
        "f_gas_no_fb_at_1e14_z0": float(gas_fraction(1e14, 0.0)),
        "f_gas_no_fb_at_1e13_z1": float(gas_fraction(1e13, 1.0)),
        "f_b": f_b,
        "ell": ell.tolist(),
        "dl_b16_fb_uK2": dl.tolist(),
        "dl_s25_uK2": s25.tolist(),
        "websky_halo_uK2": ws,
        "ratio_to_websky": {L: {"b16": float(np.interp(L, ell, dl) / w), "s25": float(np.interp(L, ell, s25) / w)}
                            for L, w in ws.items()},
    }
    (ROOT / "results" / "ksz_battaglia_websky.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
