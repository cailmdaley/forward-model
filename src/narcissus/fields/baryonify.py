"""Halo-based baryonification and gas painting of HEALPix matter shells.

Two operations share one set of halo profiles. `baryonify_shell` moves the mass
of each pixel of a lightcone shell radially around every halo of a halo
lightcone, by the displacement that turns the projected enclosed mass of a
dark-matter-only (DMO) halo into that of a dark-matter-plus-baryons (DMB) halo
(the map-level baryonification of Anbajagane, Pandey & Chang 2024, the
algorithm of BaryonForge's `BaryonifyShell`). `paint_shell` adds the projected
profile of a gas observable around every halo (Compton-y from hydrostatic
pressure, or the Thomson optical depth). Both read their profiles from a
`HaloTable` that `halo_table` builds from the Schneider et al. (2019) halo
model, as BaryonForge's `Schneider19` profiles define it: a truncated NFW dark
matter halo, a central galaxy, a cored power-law gas profile with
mass-dependent slope, adiabatically relaxed collisionless matter, and a
two-halo term. Everything from the feedback parameters to the maps is JAX and
differentiable; only the halo-pixel geometry (`halo_pairs`) is computed once
per halo catalogue on the host.

Units: comoving Mpc and solar masses (no h), halo masses are `M_200c`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..cosmology import theory
from .nbody import healpix_interp_weights

__all__ = [
    "S19_PARAMS",
    "HaloTable",
    "HaloPairs",
    "halo_table",
    "halo_pairs",
    "baryonify_shell",
    "paint_shell",
    "r200c",
    "duffy08_concentration",
]

# Physical constants, as in CCL (BaryonForge's source)
_G_SI = 6.6743e-11
_MSUN_KG = 1.988409871e30
_MPC_M = 3.085677581491367e22
_RHO_CRIT0_H2 = 277536627203.6856  # h^2 Msun Mpc^-3
_G = _G_SI / _MPC_M**3 * _MSUN_KG  # Mpc^3 Msun^-1 s^-2
_SIGMA_T = 6.652458e-29  # m^2
_M_E = 9.10938e-31  # kg
_M_P = 1.67262e-27  # kg
_C = 2.99792458e8  # m s^-1
_Y_HE = 0.24
_PTH_TO_PE = (4 - 2 * _Y_HE) / (8 - 5 * _Y_HE)  # electron share of the thermal pressure
_MU_E = 1.0 / (1.0 - _Y_HE / 2)  # mass per electron in proton masses

_DELTA_C = 1.686
_CUTOFF = 1000.0  # Mpc, BaryonForge's soft cutoff of every 3D profile
_N_RELAX = 30  # adiabatic-relaxation iterations

S19_PARAMS: dict[str, float] = {
    # dark matter: truncation radius epsilon R_200c; relaxation a, n; two-halo bias q, p
    "epsilon": 4.0,
    "a": 0.3,
    "n": 2.0,
    "q": 0.707,
    "p": 0.3,
    # gas: core theta_co R, ejection theta_ej R, inner slope beta(M) = 3 (M/M_c)^mu_beta / (1 + (M/M_c)^mu_beta),
    # outer slopes gamma, delta
    "theta_ej": 4.0,
    "theta_co": 0.1,
    "M_c": 1e14,
    "mu_beta": 0.1,
    "gamma": 2.5,
    "delta": 7.0,
    "mu_theta_ej": 0.1,
    "mu_theta_co": 0.0,
    "mu_gamma": 0.0,
    "mu_delta": 0.0,
    "M_theta_ej": 5e13,
    "M_theta_co": 5e13,
    "M_gamma": 5e13,
    "M_delta": 5e13,
    "nu_theta_ej": 0.0,
    "nu_theta_co": 0.0,
    "nu_M_c": 0.0,
    "nu_gamma": 0.0,
    "nu_delta": 0.0,
    "zeta_theta_ej": 0.0,
    "zeta_theta_co": 0.0,
    "zeta_M_c": 0.0,
    "zeta_gamma": 0.0,
    "zeta_delta": 0.0,
    # stars: f_star = 2 A / ((M/M1)^tau + (M/M1)^eta), central galaxy with tau + tau_delta, eta + eta_delta,
    # Gaussian-truncated r^-2 profile of size epsilon_h R
    "A": 0.055,
    "M1": 3e11,
    "eta": 0.3,
    "eta_delta": 0.1,
    "tau": -1.5,
    "tau_delta": 0.0,
    "epsilon_h": 0.015,
    "mu_epsilon_h": 0.0,
    "M_epsilon_h": 1e14,
    "nu_A": 0.0,
    "nu_M1": 0.0,
    "nu_eta": 0.0,
    "nu_eta_delta": 0.0,
    "nu_tau": 0.0,
    "nu_tau_delta": 0.0,
    "nu_epsilon_h": 0.0,
    "zeta_A": 0.0,
    "zeta_M1": 0.0,
    "zeta_eta": 0.0,
    "zeta_eta_delta": 0.0,
    "zeta_tau": 0.0,
    "zeta_tau_delta": 0.0,
    "zeta_epsilon_h": 0.0,
    # non-thermal pressure fraction alpha_nt f(z) (r / R)^gamma_nt
    "alpha_nt": 0.2,
    "nu_nt": 0.5,
    "gamma_nt": 0.5,
}


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HaloTable:
    """Halo profiles tabulated on `(z, M, c, r)`.

    `displacement` is the radial displacement (comoving Mpc) of a pixel at projected
    comoving distance `r` from a halo; `y` the Compton-y and `tau` the Thomson
    optical depth of the halo at that distance. Arrays have shape `(nz, nM, nc, nr)`;
    `r` is log-spaced.
    """

    z: jax.Array
    M: jax.Array
    c: jax.Array
    r: jax.Array
    displacement: jax.Array
    y: jax.Array
    tau: jax.Array

    def tree_flatten(self):
        return (self.z, self.M, self.c, self.r, self.displacement, self.y, self.tau), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HaloPairs:
    """Every (halo, pixel) pair within `epsilon_max R_200c` of a halo, padded into chunks.

    `pix` are the distinct pixels touched (RING), `pix_vec` their unit vectors;
    `slot` (chunks, chunk) indexes `pix` and `halo` the catalogue for each pair;
    padding pairs have `valid = False`. `halo_vec`, `chi` and `r200` (comoving Mpc)
    describe the haloes.
    """

    pix: jax.Array
    pix_vec: jax.Array
    slot: jax.Array
    halo: jax.Array
    valid: jax.Array
    halo_vec: jax.Array
    chi: jax.Array
    r200: jax.Array
    nside: int
    epsilon_max: float

    def tree_flatten(self):
        children = (self.pix, self.pix_vec, self.slot, self.halo, self.valid, self.halo_vec, self.chi, self.r200)
        return children, (self.nside, self.epsilon_max)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)


# ---------------------------------------------------------------------------
# Halo model
# ---------------------------------------------------------------------------


def r200c(cosmo: theory.Cosmology, M: jax.Array, z: jax.Array) -> jax.Array:
    """Comoving radius in Mpc enclosing 200 times the critical density, for `M_200c` in solar masses."""
    rho_c = _RHO_CRIT0_H2 * cosmo.h**2 * theory.hubble_e(cosmo, z) ** 2
    return (3.0 * M / (800.0 * math.pi * rho_c)) ** (1.0 / 3.0) * (1.0 + z)


def duffy08_concentration(M: jax.Array, z: jax.Array, h: float) -> jax.Array:
    """`c_200c(M, z)` of Duffy et al. (2008), full sample, for `M_200c` in solar masses."""
    return 5.71 * (M * h / 2e12) ** -0.084 * (1.0 + z) ** -0.47


def _soft_cutoff(r):
    return 1.0 / (1.0 + jnp.exp(jnp.minimum(2.0 * (r - _CUTOFF), 700.0)))


def _scaling(p, name, M, z, c, mass=True):
    """`p[name] (M / M_name)^mu_name (1 + z)^nu_name c^zeta_name`, the S19 mass, redshift and concentration scaling."""
    out = p[name] * (1.0 + z) ** p[f"nu_{name}"] * c ** p[f"zeta_{name}"]
    return out * (M / p[f"M_{name}"]) ** p[f"mu_{name}"] if mass else out


def _star_fractions(p, M, z, c, f_bar):
    A = _scaling(p, "A", M, z, c, mass=False)
    M1 = _scaling(p, "M1", M, z, c, mass=False)
    eta = _scaling(p, "eta", M, z, c, mass=False)
    tau = _scaling(p, "tau", M, z, c, mass=False)
    eta_cga = eta + _scaling(p, "eta_delta", M, z, c, mass=False)
    tau_cga = tau + _scaling(p, "tau_delta", M, z, c, mass=False)
    f_star = jnp.clip(2 * A / ((M / M1) ** tau + (M / M1) ** eta), 1e-10, f_bar)
    f_cga = jnp.clip(2 * A / ((M / M1) ** tau_cga + (M / M1) ** eta_cga), 1e-10, f_star)
    f_sga = jnp.clip(f_star - f_cga, 1e-10, None)
    f_gas = jnp.clip(f_bar - f_star, 1e-10, None)
    return f_cga, f_sga, f_gas


def _trapz_mass(rho_fn, r_lo, r_hi, n=500):
    """`int 4 pi r^2 rho dr` by the trapezoid rule on `n` log-spaced radii (BaryonForge's normalisation integrals)."""
    t = jnp.linspace(0.0, 1.0, n)
    r = r_lo[..., None] * (r_hi / r_lo)[..., None] ** t
    return jnp.trapezoid(4 * math.pi * r**2 * rho_fn(r), r, axis=-1)


def _cumulative(r, rho):
    """Enclosed mass at each node of the log grid `r`, from shell masses by the trapezoid rule in `ln r`.

    The mass inside the first node is that of a power law matching the first two nodes.
    """
    g = 4 * math.pi * r**3 * rho
    dlnr = jnp.log(r[1] / r[0])
    slope = jnp.log(rho[..., 1] / rho[..., 0]) / dlnr
    core = g[..., 0] / jnp.maximum(3.0 + slope, 0.5)
    shells = 0.5 * dlnr * (g[..., 1:] + g[..., :-1])
    return jnp.concatenate([core[..., None], core[..., None] + jnp.cumsum(shells, axis=-1)], axis=-1)


def _interp_uniform(x, x0, dx, f):
    """Linear interpolation (and extrapolation) of `f (..., n)`, tabulated at `x0 + i dx`, at `x (..., m)`."""
    n = f.shape[-1]
    t = (x - x0) / dx
    i = jnp.clip(jnp.floor(t), 0, n - 2).astype(jnp.int32)
    w = t - i
    return jnp.take_along_axis(f, i, axis=-1) * (1 - w) + jnp.take_along_axis(f, i + 1, axis=-1) * w


def _xi_linear(cosmo, z, r, n_k=8192):
    """Linear matter correlation function `xi(r, z)` on radii `r` (Mpc), shape `(nz, nr)`."""
    k = jnp.geomspace(1e-5, 1e2, n_k)
    pk = theory.linear_matter_power(cosmo, k, z)
    d2 = k**3 * pk / (2 * math.pi**2) * jnp.exp(-((k / 50.0) ** 2))
    kr = k[None, :] * r[:, None]
    j0 = jnp.where(kr < 1e-4, 1.0 - kr**2 / 6.0, jnp.sin(kr) / jnp.where(kr < 1e-4, 1.0, kr))
    return jnp.trapezoid(d2[:, None, :] * j0[None], jnp.log(k), axis=-1)


def _sigma_m(cosmo, M, z, n_k=2048):
    """RMS linear density in a top hat of mass `M`, shape `(nz, nM)`."""
    k = jnp.geomspace(1e-5, 1e2, n_k)
    pk = theory.linear_matter_power(cosmo, k, z)
    rho_m = cosmo.omega_m * _RHO_CRIT0_H2 * cosmo.h**2
    R = (3 * M / (4 * math.pi * rho_m)) ** (1.0 / 3.0)
    return jnp.sqrt(jax.vmap(lambda p: jax.vmap(lambda rr: theory._sigma_r_sq(k, p, rr))(R))(pk))


def _profiles(p, cosmo, z, M, c, r, xi, sigma):
    """3D halo components on the log grid `r` for one `(z, M, c)` curve (scalars `z, M, c`, `xi` on `r`).

    Returns the enclosed masses of the DMO halo, of the DMB halo, and of the DMB halo
    without its two-halo term, and the gas density.
    """
    f_bar = cosmo.omega_b / cosmo.omega_m
    R = r200c(cosmo, M, z)
    r_s, r_t = R / c, p["epsilon"] * R

    def nfw_shape(x):
        return 1.0 / (x / r_s * (1 + x / r_s) ** 2) / (1 + (x / r_t) ** 2) ** 2

    rho_nfw0 = M / _trapz_mass(nfw_shape, jnp.asarray(1e-6), R)

    def nfw(x):
        return rho_nfw0 * nfw_shape(x) * _soft_cutoff(x)

    m_tot = _trapz_mass(nfw, jnp.asarray(1e-6), jnp.asarray(1e3))
    f_cga, f_sga, f_gas = _star_fractions(p, M, z, c, f_bar)

    beta = 3 * (M / _scaling(p, "M_c", M, z, c, mass=False)) ** p["mu_beta"]
    beta = beta / (1 + (M / _scaling(p, "M_c", M, z, c, mass=False)) ** p["mu_beta"])
    r_co = _scaling(p, "theta_co", M, z, c) * R
    r_ej = _scaling(p, "theta_ej", M, z, c) * R
    delta = _scaling(p, "delta", M, z, c)
    gamma = _scaling(p, "gamma", M, z, c)

    def gas_shape(x):
        return 1 / (1 + x / r_co) ** beta / (1 + (x / r_ej) ** gamma) ** ((delta - beta) / gamma)

    gas_norm = f_gas * m_tot / _trapz_mass(gas_shape, jnp.asarray(1e-6), jnp.asarray(1e3))
    r_h = _scaling(p, "epsilon_h", M, z, c) * R

    rho_dm = nfw(r)
    rho_gas = gas_norm * gas_shape(r) * _soft_cutoff(r)
    rho_cga = f_cga * m_tot / (4 * math.pi**1.5 * r_h) / r**2 * jnp.exp(-((r / 2 / r_h) ** 2)) * _soft_cutoff(r)

    m_dm = _cumulative(r, rho_dm)
    m_gas = _cumulative(r, rho_gas)
    m_cga = _cumulative(r, rho_cga)

    # adiabatic relaxation of the collisionless matter (dark matter and satellite stars)
    lnr = jnp.log(r)
    x0, dx = lnr[0], lnr[1] - lnr[0]
    ln_m_dm, ln_m_cga, ln_m_gas = jnp.log(m_dm), jnp.log(m_cga), jnp.log(m_gas)
    f_clm = 1 - f_bar + f_sga

    def relax(xi_r, _):
        ln_rf = lnr + jnp.log(xi_r)
        m_f = f_clm * m_dm + jnp.exp(_interp_uniform(ln_rf, x0, dx, ln_m_cga)) + jnp.exp(
            _interp_uniform(ln_rf, x0, dx, ln_m_gas)
        )
        return p["a"] * ((m_dm / m_f) ** p["n"] - 1) + 1, None

    xi_r, _ = jax.lax.scan(relax, jnp.ones_like(r), None, length=_N_RELAX)
    m_clm = f_clm * jnp.exp(_interp_uniform(lnr - jnp.log(xi_r), x0, dx, ln_m_dm))

    at_100 = jnp.array([math.log(100.0)])
    m_dmb_100 = sum(_interp_uniform(at_100, x0, dx, m) for m in (m_clm, m_cga, m_gas))
    factor = _interp_uniform(at_100, x0, dx, m_dm)[0] / m_dmb_100[0]
    m_1h = factor * (m_clm + m_cga + m_gas)

    rho_m = cosmo.omega_m * _RHO_CRIT0_H2 * cosmo.h**2
    nu = _DELTA_C / sigma
    qnu2 = p["q"] * nu**2
    bias = 1 + (qnu2 - 1) / _DELTA_C + 2 * p["p"] / _DELTA_C / (1 + qnu2 ** p["p"])
    m_2h = _cumulative(r, rho_m * (1 + bias * xi) * _soft_cutoff(r))
    return m_dm + m_2h, m_1h + m_2h, m_1h, rho_gas, R


def _cylinder_weights(r, R, L, n_sub=16):
    """Share of the mass between consecutive nodes of `r` inside a cylinder of radius `R` and half-length `L`.

    A spherical shell of radius `s` lies inside the cylinder for `|cos theta|` between
    `sqrt(1 - R^2 / s^2)` and `L / s`; the share is averaged over `n_sub` radii per shell.
    Returns `(nR, nr)`: the first column is the mass inside the first node.
    """
    lnr = np.log(r)
    t = (np.arange(n_sub) + 0.5) / n_sub
    s = np.exp(lnr[:-1, None] + t[None, :] * np.diff(lnr)[:, None])  # (nr - 1, n_sub)
    R = np.asarray(R)[:, None, None]
    lo = np.sqrt(np.clip(1 - R**2 / s**2, 0, None))
    f = np.clip(np.minimum(1.0, L / s) - lo, 0, 1).mean(axis=-1)
    return np.concatenate([np.ones((R.shape[0], 1)), f], axis=1)


def _projection_weights(r, R, L, n_t=1025):
    """Matrix taking a 3D profile on the log grid `r` to `2 int_0^L f(sqrt(l^2 + R^2)) dl` at each `R`.

    Substitutes `l = R sinh t` and integrates by Simpson's rule in `t`, with the profile
    linear in `ln r` between nodes. Shape `(nR, nr)`.
    """
    lnr = np.log(r)
    x0, dx, n = lnr[0], lnr[1] - lnr[0], r.size
    K = np.zeros((R.size, n))
    w = np.ones(n_t)
    w[1:-1:2], w[2:-1:2] = 4, 2
    for j, Rj in enumerate(R):
        T = np.arcsinh(L / Rj)
        t = np.linspace(0, T, n_t)
        rr = Rj * np.cosh(t)
        weight = 2 * (T / (n_t - 1) / 3) * w * rr
        u = (np.log(rr) - x0) / dx
        i = np.clip(np.floor(u).astype(int), 0, n - 2)
        f = u - i
        np.add.at(K[j], i, weight * (1 - f))
        np.add.at(K[j], i + 1, weight * f)
    return K


def halo_table(
    params: dict,
    cosmo: theory.Cosmology,
    z: jax.Array,
    M: jax.Array,
    c: jax.Array,
    *,
    proj_cutoff: float,
    r: np.ndarray | None = None,
    n_grid: int = 4096,
) -> HaloTable:
    """Displacement, Compton-y and optical-depth profiles on a `(z, M, c, r)` grid.

    For each node, the DMO and DMB haloes of the Schneider et al. (2019) model give
    their mass enclosed in a cylinder of radius `R` and depth `2 proj_cutoff` along the
    line of sight; the displacement `d(R)` solves `M_DMB(R + d) = M_DMO(R)`. Pressure
    is hydrostatic in the DMB one-halo mass, times one minus the non-thermal fraction;
    `y` and `tau` are its and the electron density's projections over the same depth,
    in physical units at the halo's redshift.

    Differentiable with respect to `params` and the grid values.

    Parameters
    ----------
    params
        Model parameters, keys of `S19_PARAMS` (masses in solar masses).
    cosmo
        Cosmology (`sigma_8` or `A_s`; `m_nu = 0` to compare with CCL's defaults).
    z, M, c
        Redshift, `M_200c` (solar masses) and concentration nodes, each 1D.
    proj_cutoff
        Half-depth of the projection, comoving Mpc: half the shell thickness.
    r
        Log-spaced projected radii, comoving Mpc (default 1024 from 1e-3 to 300).
    n_grid
        Log-spaced radii of the 3D profiles, from 1e-8 Mpc to beyond `sqrt(r_max^2 + proj_cutoff^2)`.

    Returns
    -------
    HaloTable
    """
    r = np.geomspace(1e-3, 300.0, 1024) if r is None else np.asarray(r, dtype=np.float64)
    r_hi = max(2e3, 1.1 * math.hypot(r[-1], proj_cutoff))
    r3 = np.geomspace(1e-8, r_hi, n_grid)
    W = jnp.asarray(_cylinder_weights(r3, r, proj_cutoff))
    K = jnp.asarray(_projection_weights(r3, r, proj_cutoff))
    z, M, c = jnp.asarray(z, dtype=jnp.float64), jnp.asarray(M, dtype=jnp.float64), jnp.asarray(c, dtype=jnp.float64)
    r3j = jnp.asarray(r3)

    xi = _xi_linear(cosmo, z, r3j)  # (nz, n_grid)
    sigma = _sigma_m(cosmo, M, z)  # (nz, nM)

    def curve(zi, Mi, ci, xi_z, sig):
        m_dmo, m_dmb, m_1h, rho_gas, R = _profiles(params, cosmo, zi, Mi, ci, r3j, xi_z, sig)

        # cylinder masses on the projected grid, then invert
        def cyl(m):
            return W @ jnp.concatenate([m[:1], jnp.diff(m)])

        ln_dmo, ln_dmb = jnp.log(cyl(m_dmo)), jnp.log(cyl(m_dmb))
        lnR = jnp.log(jnp.asarray(r))
        inside = (ln_dmo >= ln_dmb[0]) & (ln_dmo <= ln_dmb[-1])
        disp = jnp.where(inside, jnp.exp(jnp.interp(ln_dmo, ln_dmb, lnR)) - jnp.asarray(r), 0.0)

        # hydrostatic pressure from outside in, in Msun Mpc^-1 s^-2 (comoving)
        lnr = jnp.log(r3j)
        dP = _G * m_1h * rho_gas / r3j
        P = jnp.concatenate([jnp.cumsum((0.5 * (dP[1:] + dP[:-1]) * (lnr[1] - lnr[0]))[::-1])[::-1], jnp.zeros(1)])
        f_max = 6.0 ** -params["gamma_nt"] / params["alpha_nt"]
        f_z = jnp.minimum((1 + zi) ** params["nu_nt"], (f_max - 1) * jnp.tanh(params["nu_nt"] * zi) + 1)
        f_nt = jnp.clip(params["alpha_nt"] * f_z * (r3j / R) ** params["gamma_nt"], 0, 1)
        a3 = (1 + zi) ** 3
        y = (_SIGMA_T / (_M_E * _C**2) * _MSUN_KG * _PTH_TO_PE) * a3 * (K @ (P * (1 - f_nt)))
        tau = (_SIGMA_T / _MPC_M**2 / (_MU_E * _M_P / _MSUN_KG)) * (1 + zi) ** 2 * (K @ rho_gas)
        return disp, y, tau

    zz, MM, cc = jnp.meshgrid(z, M, c, indexing="ij")
    xi_b = jnp.broadcast_to(xi[:, None, None, :], zz.shape + xi.shape[-1:])
    sig_b = jnp.broadcast_to(sigma[:, :, None], zz.shape)
    flat = [a.reshape((-1,) + a.shape[3:]) for a in (zz, MM, cc, xi_b, sig_b)]
    disp, y, tau = jax.lax.map(jax.checkpoint(lambda a: curve(*a)), tuple(flat))
    shape = zz.shape + (r.size,)
    return HaloTable(z, M, c, jnp.asarray(r), disp.reshape(shape), y.reshape(shape), tau.reshape(shape))


# ---------------------------------------------------------------------------
# Halo-pixel geometry (host)
# ---------------------------------------------------------------------------


def _ring_geometry(nside):
    """Colatitude, first pixel, pixel count and half-pixel shift of the RING rings `1 .. 4 nside - 1`."""
    ring = np.arange(1, 4 * nside)
    north = np.where(ring > 2 * nside, 4 * nside - ring, ring)
    npix = 12 * nside * nside
    cap = north < nside
    z = np.where(cap, 1 - north**2 / (3.0 * nside**2), (2 * nside - north) * 2.0 / (3 * nside))
    nr = np.where(cap, 4 * north, 4 * nside)
    start = np.where(cap, 2 * north * (north - 1), 2 * nside * (nside - 1) + (north - nside) * 4 * nside)
    shift = np.where(cap, 1, ((north - nside) & 1) == 0).astype(float)
    south = ring > 2 * nside
    z = np.where(south, -z, z)
    start = np.where(south, npix - start - nr, start)
    return np.arccos(z), start, nr, shift


def _ring_vec(theta, nr, shift, j):
    """Unit vectors of pixels `j` of rings with colatitude `theta`, `nr` pixels and half-pixel `shift`."""
    phi = (j + 0.5 * shift) * (2 * np.pi / nr)
    st = np.sin(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], axis=-1)


def _pix2vec(pix, nside):
    theta, start, nr, shift = _ring_geometry(nside)
    ring = np.searchsorted(start, pix, side="right") - 1
    return _ring_vec(theta[ring], nr[ring], shift[ring], pix - start[ring])


def _query_discs(nside, theta, phi, radius, batch=1 << 22):
    """RING pixels whose centres lie within `radius` of each `(theta, phi)`: flat `(pixel, disc)` arrays.

    Candidate pixels (each disc's ring segments) are tested `batch` at a time, so
    memory beyond the output stays bounded.
    """
    t_ring, start, nr, shift = _ring_geometry(nside)
    lo = np.searchsorted(t_ring, theta - radius, side="left")
    hi = np.searchsorted(t_ring, theta + radius, side="right")
    n_rings = hi - lo
    disc = np.repeat(np.arange(theta.size), n_rings)
    ring = np.arange(disc.size) - np.repeat(np.cumsum(n_rings) - n_rings, n_rings) + lo[disc]
    tr, nr_r, sh = t_ring[ring], nr[ring], shift[ring]
    cosdphi = (np.cos(radius[disc]) - np.cos(theta[disc]) * np.cos(tr)) / np.maximum(
        np.sin(theta[disc]) * np.sin(tr), 1e-300
    )
    dphi = np.arccos(np.clip(cosdphi, -1, 1))
    scale = nr_r / (2 * np.pi)
    j_lo = np.floor((phi[disc] - dphi) * scale - 0.5 * sh).astype(np.int64)
    j_hi = np.ceil((phi[disc] + dphi) * scale - 0.5 * sh).astype(np.int64)
    j_lo = np.where(cosdphi <= -1, 0, j_lo)
    count = np.where(cosdphi <= -1, nr_r, np.minimum(j_hi - j_lo + 1, nr_r))
    count = np.where(cosdphi >= 1 + 1e-12, 0, count)
    c = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    cos_r = np.cos(radius)
    edges = np.searchsorted(np.cumsum(count), np.arange(batch, count.sum() + batch, batch), side="right")
    pix, owner_disc = [], []
    for a, b in zip(np.concatenate([[0], edges[:-1]]), edges):
        cnt = count[a:b]
        owner = np.repeat(np.arange(a, b), cnt)
        j = np.mod(np.arange(owner.size) - np.repeat(np.cumsum(cnt) - cnt, cnt) + j_lo[owner], nr_r[owner])
        d = disc[owner]
        keep = np.einsum("ij,ij->i", _ring_vec(tr[owner], nr_r[owner], sh[owner], j), c[d]) > cos_r[d]
        pix.append((start[ring[owner]] + j)[keep].astype(np.int32))
        owner_disc.append(d[keep].astype(np.int32))
    return np.concatenate(pix), np.concatenate(owner_disc)


def halo_pairs(
    cosmo: theory.Cosmology,
    nside: int,
    theta: np.ndarray,
    phi: np.ndarray,
    z: np.ndarray,
    M: np.ndarray,
    *,
    epsilon_max: float = 20.0,
    min_pixels: int = 4,
    chunk: int = 1 << 20,
) -> HaloPairs:
    """Pixels within `epsilon_max R_200c` of each halo: the geometry `baryonify_shell` and `paint_shell` use.

    A halo with fewer than `min_pixels` pixel centres in its disc uses the four pixels
    around its centre instead (as BaryonForge does when baryonifying; set
    `min_pixels = 0` to paint only pixel centres inside the disc). Runs on the host in
    NumPy, once per halo catalogue.

    Parameters
    ----------
    cosmo
        Cosmology for distances and `R_200c`.
    nside
        HEALPix resolution of the shells (RING ordering).
    theta, phi
        Halo colatitude and longitude, radians.
    z, M
        Halo redshift and `M_200c` (solar masses).
    epsilon_max
        Disc radius in units of `R_200c`.
    min_pixels
        Minimum pixel count of a disc before falling back to the four nearest pixels.
    chunk
        Pairs per chunk of the scatter in `baryonify_shell` and `paint_shell`.

    Returns
    -------
    HaloPairs
    """
    theta, phi = np.asarray(theta, np.float64), np.mod(np.asarray(phi, np.float64), 2 * np.pi)
    z, M = np.asarray(z, np.float64), np.asarray(M, np.float64)
    chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z)))
    R = np.asarray(r200c(cosmo, jnp.asarray(M), jnp.asarray(z)))
    pix, halo = _query_discs(nside, theta, phi, epsilon_max * R / chi)
    if min_pixels > 0:
        small = np.flatnonzero(np.bincount(halo, minlength=theta.size) < min_pixels)
        if small.size:
            near, _ = healpix_interp_weights(jnp.asarray(theta[small]), jnp.asarray(phi[small]), nside)
            keep = ~np.isin(halo, small)
            pix = np.concatenate([pix[keep], np.asarray(near).ravel()])
            halo = np.concatenate([halo[keep], np.repeat(small, 4)])
    touched = np.zeros(12 * nside * nside, bool)
    touched[pix] = True
    upix = np.flatnonzero(touched)
    slot = np.cumsum(touched) - 1
    slot = slot[pix]
    n = pix.size
    n_chunks = max(1, -(-n // chunk))
    size = -(-n // n_chunks)
    pad = n_chunks * size - n

    def padded(a):
        return np.concatenate([a, np.zeros(pad, a.dtype)]).reshape(n_chunks, size)

    halo_vec = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    return HaloPairs(
        pix=jnp.asarray(upix),
        pix_vec=jnp.asarray(_pix2vec(upix, nside)),
        slot=jnp.asarray(padded(slot.astype(np.int32))),
        halo=jnp.asarray(padded(halo.astype(np.int32))),
        valid=jnp.asarray(padded(np.ones(n, bool))),
        halo_vec=jnp.asarray(halo_vec),
        chi=jnp.asarray(chi),
        r200=jnp.asarray(R),
        nside=int(nside),
        epsilon_max=float(epsilon_max),
    )


# ---------------------------------------------------------------------------
# Shell operations
# ---------------------------------------------------------------------------


def _axis_weights(grid, x):
    """Lower node and weight of linear interpolation on `grid` at `x`, clamped to the grid."""
    n = grid.shape[0]
    if n == 1:
        return jnp.zeros(x.shape, jnp.int32), jnp.zeros_like(x)
    i = jnp.clip(jnp.searchsorted(grid, x, side="right") - 1, 0, n - 2)
    w = jnp.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
    return i, w


def _halo_curves(table, values, z, M, c):
    """Profiles of each halo on the table's `r` grid: multilinear in `ln(1 + z)`, `ln M` and `c`. `(nh, nr)`."""
    out = 0.0
    axes = [(jnp.log1p(table.z), jnp.log1p(z)), (jnp.log(table.M), jnp.log(M)), (table.c, c)]
    (iz, wz), (im, wm), (ic, wc) = [_axis_weights(g, x) for g, x in axes]
    for dz in (0, 1):
        for dm in (0, 1):
            for dc in (0, 1):
                w = (wz if dz else 1 - wz) * (wm if dm else 1 - wm) * (wc if dc else 1 - wc)
                jz = jnp.minimum(iz + dz, table.z.size - 1)
                jm = jnp.minimum(im + dm, table.M.size - 1)
                jc = jnp.minimum(ic + dc, table.c.size - 1)
                out = out + w[:, None] * values[jz, jm, jc]
    return out


def _pair_sum(body, shape, curves, consts, chunks):
    """`sum_chunks zeros(shape).at[idx].add(val)` with `idx, val = body(curves, consts, chunk)`.

    The chunks run in a scan; reverse mode replays them, differentiating with respect
    to `curves` only, so memory does not grow with the number of pairs.
    """

    @jax.custom_vjp
    def run(curves, consts, chunks):
        def step(acc, ch):
            idx, val = body(curves, consts, ch)
            return acc.at[idx].add(val), None

        return jax.lax.scan(step, jnp.zeros(shape, curves.dtype), chunks)[0]

    def fwd(curves, consts, chunks):
        return run(curves, consts, chunks), (curves, consts, chunks)

    def bwd(res, cot):
        curves, consts, chunks = res

        def step(g, ch):
            val, vjp, idx = jax.vjp(lambda cv: body(cv, consts, ch)[::-1], curves, has_aux=True)
            return g + vjp(cot[idx])[0], None

        return jax.lax.scan(step, jnp.zeros_like(curves), chunks)[0], None, None

    run.defvjp(fwd, bwd)
    return run(curves, consts, chunks)


def _pair_r(consts, s, h):
    """Each pair's pixel unit vector, offset from its halo, chord length and comoving separation."""
    pix_vec, halo_vec, chi = consts[:3]
    v = pix_vec[s]
    diff = v - halo_vec[h]
    chord = jnp.sqrt(jnp.sum(diff**2, axis=-1))
    return v, diff, chord, chord * chi[h]


def _read_r(r_grid, curves, h, r):
    """Each pair's profile value at comoving separation `r` (linear in `ln r`), and whether `r` is on the grid."""
    lnr = jnp.log(r_grid)
    t = (jnp.log(jnp.maximum(r, 1e-300)) - lnr[0]) / (lnr[1] - lnr[0])
    n = r_grid.size
    i = jnp.clip(jnp.floor(t), 0, n - 2).astype(jnp.int32)
    w = jnp.clip(t - i, 0.0, 1.0)
    val = curves[h, i] * (1 - w) + curves[h, i + 1] * w
    return val, (t >= 0) & (t <= n - 1)


def _displace(curves, consts, chunk):
    s, h, valid = chunk
    v, diff, chord, r = _pair_r(consts, s, h)
    chi, r_max, r_grid = consts[2:]
    d, on_grid = _read_r(r_grid, curves, h, r)
    d = jnp.where(valid & on_grid & (r > 0) & (r < r_max[h]), d, 0.0)
    step = d / chi[h] / jnp.where(chord > 0, chord, 1.0)
    moved = v + step[:, None] * diff
    moved = moved / jnp.sqrt(jnp.sum(moved**2, axis=-1, keepdims=True))
    return s, moved - v


def _paint(curves, consts, chunk):
    s, h, valid = chunk
    _, _, _, r = _pair_r(consts, s, h)
    pix, r_grid = consts[3:]
    val, _ = _read_r(r_grid, curves, h, r)
    return pix[s], jnp.where(valid, jnp.exp(val), 0.0)


def baryonify_shell(
    shell: jax.Array, pairs: HaloPairs, table: HaloTable, z: jax.Array, M: jax.Array, c: jax.Array
) -> jax.Array:
    """Move the mass of a shell radially around every halo by the baryonification displacement.

    Each pixel's unit vector moves by the sum over haloes of its displacement
    `d(r; z, M, c)` along the direction away from the halo centre, where `r` is its
    comoving projected distance (zero beyond `epsilon_max R_200c` or outside the
    table's `r`); the pixel's content is then redistributed onto the four pixels
    around its new position with bilinear weights. Pixels no halo moves keep their
    content, and the total is conserved exactly.

    Differentiable with respect to `shell` and `table` (hence the model parameters).

    Parameters
    ----------
    shell
        HEALPix RING map of mass (or particle counts, or `1 + delta`): anything proportional to mass per pixel.
    pairs
        `halo_pairs` for the shell's `nside` and these haloes.
    table
        `halo_table` covering the haloes' redshifts, masses and concentrations.
    z, M, c
        Halo redshift, `M_200c` (solar masses) and concentration.

    Returns
    -------
    The baryonified map, same shape as `shell`.
    """
    curves = _halo_curves(table, table.displacement, z, M, c)
    consts = (pairs.pix_vec, pairs.halo_vec, pairs.chi, pairs.epsilon_max * pairs.r200, table.r)
    offsets = _pair_sum(_displace, pairs.pix_vec.shape, curves, consts, (pairs.slot, pairs.halo, pairs.valid))
    new = pairs.pix_vec + offsets
    theta = jnp.arccos(jnp.clip(new[:, 2] / jnp.sqrt(jnp.sum(new**2, axis=-1)), -1.0, 1.0))
    phi = jnp.mod(jnp.arctan2(new[:, 1], new[:, 0]), 2 * math.pi)
    p4, w4 = healpix_interp_weights(theta, phi, pairs.nside)
    still = jnp.all(offsets == 0, axis=-1)
    p4 = jnp.where(still[:, None], pairs.pix[:, None], p4)
    w4 = jnp.where(still[:, None], jnp.array([1.0, 0.0, 0.0, 0.0]), w4)
    values = shell[pairs.pix]
    return shell.at[pairs.pix].set(0.0).at[p4].add(w4 * values[:, None])


def paint_shell(
    pairs: HaloPairs, table: HaloTable, z: jax.Array, M: jax.Array, c: jax.Array, *, field: str = "y"
) -> jax.Array:
    """Paint the projected profile `field` (`"y"` or `"tau"`) of every halo onto a HEALPix map.

    Each pixel within a halo's disc gets the profile value at its centre's comoving
    projected distance, interpolated in the logarithm of the profile (held at the
    table's innermost value below `r[0]`). The map has `12 nside^2` pixels in RING
    ordering.

    Differentiable with respect to `table` (hence the model parameters).
    """
    curves = _halo_curves(table, jnp.log(jnp.maximum(getattr(table, field), 1e-300)), z, M, c)
    consts = (pairs.pix_vec, pairs.halo_vec, pairs.chi, pairs.pix, table.r)
    return _pair_sum(_paint, (12 * pairs.nside**2,), curves, consts, (pairs.slot, pairs.halo, pairs.valid))
