"""Field-level baryonification and non-NLA intrinsic alignment stress-test utilities.

Strictly mock-based module bridging ``narcissus.fields.baryonify`` (Schneider19
map-level halo shell baryonification), ``narcissus.fields.alignments`` (NLA,
projected-shell infusion delta-NLA / TATT, and 1-loop TATT), and
``narcissus.galaxies.halo_alignments`` (halo-based central + satellite IA) onto
the UNIONS ``nside=1024`` beyond-2pt Flow SBI mirror.

Design note on halos
--------------------
``narcissus`` does not include a 3D FOF/Rockstar halo finder. As documented in
``docs/tools/baryonify.md``, passing linearly biased random Poisson halos to
``baryonify_shell`` would push mass out of empty pixels rather than collapsed
structures. Here, ``sample_lightcone_halos_from_shells`` identifies the actual
local overdensity peaks of each PM lightcone shell inside the buffered survey
footprint and abundance-matches them monotonically to the Sheth-Tormen (1999)
halo mass function for that shell's comoving volume. Every halo therefore sits
on a genuine collapsed peak of the N-body shell, and all baryonification and
halo-IA stress modes share the exact same CRN halo geometry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import alignments, baryonify as bfy, lensing, nbody, sht
from narcissus.galaxies import halo_alignments as ha

__all__ = [
    "BaryonifyRegime",
    "S19_REGIMES",
    "ALT_BARYONIFY_REGIMES",
    "PGD_TAKAHASHI_FIDUCIAL",
    "PgdPrior",
    "EmpiricalDR1DESIHaloIAPrior",
    "S19TableGrid",
    "ShellHaloCatalog",
    "buffered_footprint_pixels",
    "sheth_tormen_hmf",
    "sample_lightcone_halos_from_shells",
    "build_s19_regime_table",
    "build_s19_table_grid",
    "build_s25_table",
    "baryonify_lightcone_shells",
    "compute_unit_satellite_ia_maps",
    "compute_ia_shear_maps",
    "summarize_observable_residuals",
]

# Physical constants for Sheth-Tormen HMF (Msun / Mpc^3, no h)
_RHO_CRIT0_H2 = 277536627203.6856
_DELTA_C = 1.686
_ST_A = 0.3222
_ST_Q = 0.707
_ST_P = 0.3


@dataclass(frozen=True)
class BaryonifyRegime:
    """Schneider et al. (2019) baryonification feedback regime specification."""

    name: str
    label: str
    log10_mc: float
    theta_ej: float
    mu_beta: float = 0.21
    theta_co: float = 0.10
    gamma: float = 2.5
    delta: float = 7.0

    def to_s19_params(self) -> dict[str, jax.Array]:
        params = dict(bfy.S19_PARAMS)
        params["M_c"] = 10.0 ** float(self.log10_mc)
        params["theta_ej"] = float(self.theta_ej)
        params["mu_beta"] = float(self.mu_beta)
        params["theta_co"] = float(self.theta_co)
        params["gamma"] = float(self.gamma)
        params["delta"] = float(self.delta)
        return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in params.items()}


S19_REGIMES: dict[str, BaryonifyRegime] = {
    "baryonify_weak": BaryonifyRegime(
        name="baryonify_weak",
        label="Weak / BAHAMAS-7.6",
        log10_mc=13.2,
        theta_ej=3.0,
        mu_beta=0.21,
    ),
    "baryonify_fiducial": BaryonifyRegime(
        name="baryonify_fiducial",
        label="Fiducial / BAHAMAS-7.8",
        log10_mc=13.8,
        theta_ej=4.2,
        mu_beta=0.21,
    ),
    "baryonify_strong": BaryonifyRegime(
        name="baryonify_strong",
        label="Strong / BAHAMAS-8.0",
        log10_mc=14.5,
        theta_ej=6.0,
        mu_beta=0.21,
    ),
}

ALT_BARYONIFY_REGIMES: dict[str, BaryonifyRegime] = {
    "baryonify_alt_profile": BaryonifyRegime(
        name="baryonify_alt_profile",
        label="Alt S19 Profile (steep mu_beta=0.65, flat gamma=1.2, delta=3.5, theta_co=0.35)",
        log10_mc=13.8,
        theta_ej=4.2,
        mu_beta=0.65,
        theta_co=0.35,
        gamma=1.2,
        delta=3.5,
    ),
    "baryonify_extreme_ood": BaryonifyRegime(
        name="baryonify_extreme_ood",
        label="Extreme OOD S19 (log10 M_c=15.8, theta_ej=10.0, steep mu_beta=0.80)",
        log10_mc=15.8,
        theta_ej=10.0,
        mu_beta=0.80,
        theta_co=0.40,
        gamma=1.0,
        delta=3.0,
    ),
}

# Upstream Takahashi-calibrated PGD sub-grid parameters (narcissus 12c1411, results/subgrid_validation.json)
PGD_TAKAHASHI_FIDUCIAL = nbody.Pgd(
    alpha=0.1304181023250479,
    mu=-0.20841788001528147,
    k_l=0.018563487800695597,
    k_s=0.17632983489170556,
)


@dataclass(frozen=True)
class PgdPrior:
    """Calibrated PGD sub-grid matter prior bracketing Takahashi / emulator uncertainty.

    Scales the upstream ``12c1411`` Takahashi-fitted PGD amplitude ``alpha`` and
    redshift slope ``mu`` while preserving ``ArrayLike`` compatibility with
    ``narcissus.fields.nbody.pm_shells(..., pgd=...)``.
    """

    alpha_fid: float = float(PGD_TAKAHASHI_FIDUCIAL.alpha)
    mu_fid: float = float(PGD_TAKAHASHI_FIDUCIAL.mu)
    k_l_fid: float = float(PGD_TAKAHASHI_FIDUCIAL.k_l)
    k_s_fid: float = float(PGD_TAKAHASHI_FIDUCIAL.k_s)
    alpha_scale_bounds: tuple[float, float] = (0.65, 1.35)
    mu_bounds: tuple[float, float] = (-0.40, 0.00)

    def make_pgd(
        self,
        alpha_scale: float = 1.0,
        mu: float | None = None,
        *,
        as_jax: bool = True,
    ) -> nbody.Pgd:
        """Construct a ``nbody.Pgd`` object at ``(alpha_scale, mu)``."""
        a_val = float(self.alpha_fid) * float(alpha_scale)
        m_val = float(self.mu_fid if mu is None else mu)
        if as_jax:
            return nbody.Pgd(
                alpha=jnp.asarray(a_val, dtype=jnp.float64),
                mu=jnp.asarray(m_val, dtype=jnp.float64),
                k_l=jnp.asarray(float(self.k_l_fid), dtype=jnp.float64),
                k_s=jnp.asarray(float(self.k_s_fid), dtype=jnp.float64),
            )
        return nbody.Pgd(
            alpha=a_val,
            mu=m_val,
            k_l=float(self.k_l_fid),
            k_s=float(self.k_s_fid),
        )


@dataclass(frozen=True)
class EmpiricalDR1DESIHaloIAPrior:
    """Empirical 1-halo satellite IA prior from Curiosity Delta Burst 23 (Euclid DR1 VIS x DESI DR1).

    Across 85,368 matched Euclid DR1 Wide North VIS x DESI DR1 galaxies (zero real UNIONS
    shear), red early-type galaxies show a 4.8-sigma 2-halo radial alignment while blue
    discs are null, and the UNIONS-mix (f_red=0.25, f_sat=0.25) 1-halo satellite alignment
    amplitude is bounded to ``|a_s,eff| <= 0.0030`` (95% CL, 4.6x below Wave 15's fiducial).
    """

    a_s_eff_mean: float = -0.000452410512699908
    a_s_eff_err: float = 0.0012911213940845973
    a_s_eff_95_abs: float = 0.0030
    a_s_red_95_upper: float = 0.003501305057613501
    a_s_blue_95_abs: float = 0.0036722231448087666
    f_red: float = 0.25
    f_sat: float = 0.25
    red_2h_snr: float = -4.754087877266912

    @property
    def a_s_eff_bounds(self) -> tuple[float, float]:
        return (-float(self.a_s_eff_95_abs), float(self.a_s_eff_95_abs))


@dataclass(frozen=True)
class S19TableGrid:
    """Precomputed 3D ``(Omega_m, log10 M_c, theta_ej)`` grid of Schneider19 ``HaloTable`` displacements."""

    omega_m_nodes: np.ndarray
    log10_mc_nodes: np.ndarray
    theta_ej_nodes: np.ndarray
    z_nodes: np.ndarray
    m_nodes: np.ndarray
    c_nodes: np.ndarray
    r_grid: np.ndarray
    # Shape: (n_om, n_mc, n_tej, n_z, n_m, n_c, n_r), float32 for compact storage
    displacement_grid: np.ndarray

    def interpolate(self, omega_m: float, log10_mc: float, theta_ej: float) -> bfy.HaloTable:
        """Trilinearly interpolate a Schneider19 ``HaloTable`` at ``(omega_m, log10_mc, theta_ej)``."""
        def _bracket(nodes: np.ndarray, val: float) -> tuple[int, int, float]:
            if nodes.size == 1:
                return 0, 0, 0.0
            v = float(np.clip(val, nodes[0], nodes[-1]))
            i = int(np.clip(np.searchsorted(nodes, v, side="right") - 1, 0, nodes.size - 2))
            w = (v - float(nodes[i])) / max(float(nodes[i + 1] - nodes[i]), 1e-12)
            return i, i + 1, float(np.clip(w, 0.0, 1.0))

        i0, i1, w_om = _bracket(self.omega_m_nodes, omega_m)
        j0, j1, w_mc = _bracket(self.log10_mc_nodes, log10_mc)
        k0, k1, w_te = _bracket(self.theta_ej_nodes, theta_ej)

        g = self.displacement_grid
        disp = (
            (1.0 - w_om) * (1.0 - w_mc) * (1.0 - w_te) * g[i0, j0, k0]
            + (1.0 - w_om) * (1.0 - w_mc) * w_te * g[i0, j0, k1]
            + (1.0 - w_om) * w_mc * (1.0 - w_te) * g[i0, j1, k0]
            + (1.0 - w_om) * w_mc * w_te * g[i0, j1, k1]
            + w_om * (1.0 - w_mc) * (1.0 - w_te) * g[i1, j0, k0]
            + w_om * (1.0 - w_mc) * w_te * g[i1, j0, k1]
            + w_om * w_mc * (1.0 - w_te) * g[i1, j1, k0]
            + w_om * w_mc * w_te * g[i1, j1, k1]
        )
        disp_j = jnp.asarray(disp, dtype=jnp.float64)
        zeros_j = jnp.zeros_like(disp_j)
        return bfy.HaloTable(
            z=jnp.asarray(self.z_nodes, dtype=jnp.float64),
            M=jnp.asarray(self.m_nodes, dtype=jnp.float64),
            c=jnp.asarray(self.c_nodes, dtype=jnp.float64),
            r=jnp.asarray(self.r_grid, dtype=jnp.float64),
            displacement=disp_j,
            y=zeros_j,
            tau=zeros_j,
        )

    def to_npz_dict(self, prefix: str = "s19grid_") -> dict[str, np.ndarray]:
        return {
            f"{prefix}omega_m_nodes": self.omega_m_nodes,
            f"{prefix}log10_mc_nodes": self.log10_mc_nodes,
            f"{prefix}theta_ej_nodes": self.theta_ej_nodes,
            f"{prefix}z_nodes": self.z_nodes,
            f"{prefix}m_nodes": self.m_nodes,
            f"{prefix}c_nodes": self.c_nodes,
            f"{prefix}r_grid": self.r_grid,
            f"{prefix}displacement_grid": self.displacement_grid,
        }

    @classmethod
    def from_npz(cls, npz_obj: Mapping[str, np.ndarray], prefix: str = "s19grid_") -> S19TableGrid:
        return cls(
            omega_m_nodes=np.asarray(npz_obj[f"{prefix}omega_m_nodes"], dtype=np.float64),
            log10_mc_nodes=np.asarray(npz_obj[f"{prefix}log10_mc_nodes"], dtype=np.float64),
            theta_ej_nodes=np.asarray(npz_obj[f"{prefix}theta_ej_nodes"], dtype=np.float64),
            z_nodes=np.asarray(npz_obj[f"{prefix}z_nodes"], dtype=np.float64),
            m_nodes=np.asarray(npz_obj[f"{prefix}m_nodes"], dtype=np.float64),
            c_nodes=np.asarray(npz_obj[f"{prefix}c_nodes"], dtype=np.float64),
            r_grid=np.asarray(npz_obj[f"{prefix}r_grid"], dtype=np.float64),
            displacement_grid=np.asarray(npz_obj[f"{prefix}displacement_grid"], dtype=np.float32),
        )


@dataclass(frozen=True)
class ShellHaloCatalog:
    """Peak-abundance-matched halo catalogue for a single lightcone shell."""

    shell_index: int
    z_eff: float
    chi_eff: float
    theta: np.ndarray  # colatitude [rad]
    phi: np.ndarray    # longitude [rad]
    ra: np.ndarray     # [deg]
    dec: np.ndarray    # [deg]
    z: np.ndarray      # halo redshift
    mass: np.ndarray   # M_200c [Msun]
    conc: np.ndarray   # c_200c
    r200: np.ndarray   # R_200c [comoving Mpc]
    pix: np.ndarray    # HEALPix RING pixel index


def buffered_footprint_pixels(
    nside: int,
    fp_pixels: np.ndarray,
    *,
    buffer_deg: float = 2.0,
) -> np.ndarray:
    """Return sorted RING pixels within ``buffer_deg`` of ``fp_pixels``."""
    npix = hp.nside2npix(int(nside))
    mask = np.zeros(npix, dtype=np.float64)
    mask[np.asarray(fp_pixels, dtype=np.int64)] = 1.0
    if buffer_deg <= 0.0:
        return np.flatnonzero(mask > 0.5).astype(np.int64)
    # Fast harmonic Gaussian dilation (exact to ~1 pixel and avoids per-pixel query_disc)
    fwhm_rad = math.radians(float(buffer_deg))
    sm = hp.smoothing(mask, fwhm=fwhm_rad, lmax=min(2 * int(nside), 512))
    buf = (mask > 0.5) | (sm > 0.02)
    return np.flatnonzero(buf).astype(np.int64)


def sheth_tormen_hmf(
    cosmo: theory.Cosmology,
    z: float,
    log10_m_grid: np.ndarray,
) -> np.ndarray:
    """Comoving Sheth-Tormen halo mass function dn/d(log10 M) in Mpc^-3 dex^-1."""
    log10_m = np.asarray(log10_m_grid, dtype=np.float64)
    mass = 10.0 ** log10_m
    rho_m0 = float(cosmo.omega_m) * _RHO_CRIT0_H2 * (float(cosmo.h) ** 2)
    radii = (3.0 * mass / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)

    k_grid = np.geomspace(1e-4, 30.0, 512)
    pk_z = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k_grid), float(z)), dtype=np.float64)
    lnk = np.log(k_grid)

    # Top-hat window W(kR)
    kr = k_grid[None, :] * radii[:, None]
    w_th = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr**3))
    integrand = (k_grid[None, :] ** 3) * pk_z[None, :] * (w_th**2) / (2.0 * math.pi**2)
    sigma2 = np.trapezoid(integrand, lnk, axis=1)
    sigma = np.sqrt(np.maximum(sigma2, 1e-18))

    dlnsig_inv_dlnm = -np.gradient(np.log(sigma), np.log(mass))
    nu = _DELTA_C / sigma
    nu_p = math.sqrt(_ST_Q) * nu
    f_st = _ST_A * math.sqrt(2.0 / math.pi) * (1.0 + nu_p ** (-2.0 * _ST_P)) * nu_p * np.exp(-0.5 * nu_p**2)
    dn_dlnm = (rho_m0 / mass) * f_st * np.maximum(dlnsig_inv_dlnm, 0.0)
    return dn_dlnm * math.log(10.0)


def sample_lightcone_halos_from_shells(
    cosmo: theory.Cosmology,
    shells_delta: np.ndarray,
    chi_edges: np.ndarray,
    *,
    nside: int,
    fp_buf: np.ndarray,
    log10_m_min: float = 13.5,
    log10_m_max: float = 15.3,
    max_halos_per_shell: int = 12_000,
    seed: int = 0,
) -> list[ShellHaloCatalog]:
    """Identify local overdensity peaks in each PM shell and abundance-match to Sheth-Tormen HMF.

    Every halo is placed on a genuine local maximum of ``shells_delta[s]`` inside
    ``fp_buf`` so ``baryonify_shell`` displaces mass around real collapsed structures
    in the N-body lightcone.
    """
    shells = np.asarray(shells_delta, dtype=np.float64)
    chi_ed = np.asarray(chi_edges, dtype=np.float64)
    n_shells = shells.shape[0]
    npix = hp.nside2npix(int(nside))
    fp_buf = np.asarray(fp_buf, dtype=np.int64)
    f_sky_buf = float(fp_buf.size) / float(npix)

    # Precompute 8 HEALPix neighbors of fp_buf once for peak detection
    nbrs = hp.get_all_neighbours(int(nside), fp_buf)  # (8, n_buf)
    nbrs_safe = np.where(nbrs >= 0, nbrs, fp_buf[None, :])
    theta_buf, phi_buf = hp.pix2ang(int(nside), fp_buf)

    bg = jax.jit(nbody.background)(cosmo)
    chi_mid = 0.5 * (chi_ed[:-1] + chi_ed[1:])
    # Compute all shell redshifts & linear P(k, z_mid) in a SINGLE batched call (avoids per-shell GPU recompiles)
    chi_all_q = np.concatenate([chi_ed, chi_mid])
    a_all_q = np.asarray(bg.a_of_chi(jnp.asarray(chi_all_q, dtype=jnp.float64)), dtype=np.float64)
    z_ed = 1.0 / a_all_q[: n_shells + 1] - 1.0
    z_lo = z_ed[:-1]
    z_hi = z_ed[1:]
    z_mid = 1.0 / a_all_q[n_shells + 1 :] - 1.0

    # Precompute a(chi) lookup on CPU for fast O(N) halo redshift interpolation (exact to < 1e-8)
    chi_lut = np.linspace(float(chi_ed[0]), float(chi_ed[-1]), 2048, dtype=np.float64)
    a_lut = np.asarray(bg.a_of_chi(jnp.asarray(chi_lut, dtype=jnp.float64)), dtype=np.float64)

    # Batched Sheth-Tormen HMF across all n_shells at once
    log10_m_grid = np.linspace(float(log10_m_min), float(log10_m_max), 80)
    mass_grid = 10.0 ** log10_m_grid
    rho_m0 = float(cosmo.omega_m) * _RHO_CRIT0_H2 * (float(cosmo.h) ** 2)
    radii_grid = (3.0 * mass_grid / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)
    k_grid = np.geomspace(1e-4, 30.0, 512)
    lnk = np.log(k_grid)
    pk_all = np.asarray(
        theory.linear_matter_power(cosmo, jnp.asarray(k_grid, dtype=jnp.float64), jnp.asarray(z_mid, dtype=jnp.float64)),
        dtype=np.float64,
    )
    if pk_all.ndim == 1:
        pk_all = pk_all[None, :]
    kr = k_grid[None, :] * radii_grid[:, None]
    w_th2 = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr**3)) ** 2
    k3_w2 = (k_grid[None, :] ** 3) * w_th2 / (2.0 * math.pi**2)

    rng = np.random.default_rng(int(seed))
    catalogs: list[ShellHaloCatalog] = []
    om0 = float(cosmo.omega_m)
    ol0 = 1.0 - om0
    h0 = float(cosmo.h)
    w0 = float(cosmo.w0)

    for s in range(n_shells):
        vol_s = (4.0 * math.pi / 3.0) * (chi_ed[s + 1] ** 3 - chi_ed[s] ** 3) * f_sky_buf
        sigma2 = np.trapezoid(k3_w2 * pk_all[s][None, :], lnk, axis=1)
        sigma = np.sqrt(np.maximum(sigma2, 1e-18))
        dlnsig_inv_dlnm = -np.gradient(np.log(sigma), np.log(mass_grid))
        nu = _DELTA_C / sigma
        nu_p = math.sqrt(_ST_Q) * nu
        f_st = _ST_A * math.sqrt(2.0 / math.pi) * (1.0 + nu_p ** (-2.0 * _ST_P)) * nu_p * np.exp(-0.5 * nu_p**2)
        dn_dlog10m = (rho_m0 / mass_grid) * f_st * np.maximum(dlnsig_inv_dlnm, 0.0) * math.log(10.0)
        # Cumulative number N(>M) from high mass down to log10_m_min
        cdf_rev = np.concatenate(
            [[0.0], np.cumsum(0.5 * (dn_dlog10m[:-1] + dn_dlog10m[1:]) * np.diff(log10_m_grid))[::-1]]
        )
        n_expected = float(cdf_rev[-1] * vol_s)
        n_target = min(int(round(n_expected)), int(max_halos_per_shell))

        d_map = shells[s]
        d_buf = d_map[fp_buf]
        d_nbr = d_map[nbrs_safe]  # (8, n_buf)
        # Local maximum above positive overdensity threshold
        is_peak = (d_buf > 0.15) & np.all(d_buf[None, :] >= d_nbr, axis=0)
        peak_idx = np.flatnonzero(is_peak)

        if peak_idx.size < n_target:
            # Fill remaining slots from highest-density non-peak pixels if PM grid is coarse
            non_peak = np.flatnonzero(~is_peak & (d_buf > 0.15))
            if non_peak.size > 0:
                extra = min(n_target - peak_idx.size, non_peak.size)
                top_extra = non_peak[np.argpartition(d_buf[non_peak], -extra)[-extra:]]
                peak_idx = np.concatenate([peak_idx, top_extra])

        n_use = min(int(n_target), int(peak_idx.size))
        if n_use == 0:
            empty = np.zeros(0, dtype=np.float64)
            catalogs.append(
                ShellHaloCatalog(
                    shell_index=s, z_eff=float(z_mid[s]), chi_eff=float(chi_mid[s]),
                    theta=empty, phi=empty, ra=empty, dec=empty, z=empty,
                    mass=empty, conc=empty, r200=empty, pix=np.zeros(0, dtype=np.int64),
                )
            )
            continue

        # Sort peaks from highest to lowest overdensity and keep top n_use
        order = np.argsort(d_buf[peak_idx])[::-1][:n_use]
        sel_buf = peak_idx[order]

        # Monotonic abundance matching to Sheth-Tormen N(>M)
        rank_counts = (np.arange(n_use, dtype=np.float64) + 0.5) / max(vol_s, 1e-12)
        m_rev = log10_m_grid[::-1]
        log10_m_h = np.interp(rank_counts, cdf_rev, m_rev, left=m_rev[0], right=m_rev[-1])
        mass_h = 10.0 ** log10_m_h

        # Uniform radial placement within shell [z_lo, z_hi] (volume-weighted in chi^3)
        u_chi = rng.uniform(0.0, 1.0, size=n_use)
        chi_h = (chi_ed[s] ** 3 + u_chi * (chi_ed[s + 1] ** 3 - chi_ed[s] ** 3)) ** (1.0 / 3.0)
        a_h = np.interp(chi_h, chi_lut, a_lut)
        z_h = np.clip(1.0 / a_h - 1.0, max(float(z_lo[s]), 1e-4), float(z_hi[s]))

        # Duffy+08 concentration & comoving R_200c directly in NumPy (exact match to bfy, zero GPU recompile)
        c_mean = 5.71 * (mass_h * h0 / 2e12) ** -0.084 * (1.0 + z_h) ** -0.47
        c_h = np.clip(c_mean * 10.0 ** rng.normal(0.0, 0.11, size=n_use), 1.5, 18.0)
        ez2 = om0 * (1.0 + z_h) ** 3 + ol0 * (1.0 + z_h) ** (3.0 * (1.0 + w0))
        rho_c = _RHO_CRIT0_H2 * (h0**2) * ez2
        r200_h = (3.0 * mass_h / (800.0 * math.pi * rho_c)) ** (1.0 / 3.0) * (1.0 + z_h)

        th_h = theta_buf[sel_buf]
        ph_h = phi_buf[sel_buf]
        ra_h = np.degrees(ph_h)
        dec_h = 90.0 - np.degrees(th_h)
        pix_h = fp_buf[sel_buf]

        catalogs.append(
            ShellHaloCatalog(
                shell_index=s,
                z_eff=float(z_mid[s]),
                chi_eff=float(chi_mid[s]),
                theta=th_h,
                phi=ph_h,
                ra=ra_h,
                dec=dec_h,
                z=z_h,
                mass=mass_h,
                conc=c_h,
                r200=r200_h,
                pix=pix_h,
            )
        )
    return catalogs


def build_s19_regime_table(
    cosmo: theory.Cosmology,
    regime: BaryonifyRegime,
    *,
    z_nodes: np.ndarray | None = None,
    m_nodes: np.ndarray | None = None,
    c_nodes: np.ndarray | None = None,
    r_grid: np.ndarray | None = None,
    proj_cutoff: float = 150.0,
    n_grid: int = 1024,
) -> bfy.HaloTable:
    """Build a reusable Schneider19 ``HaloTable`` covering the lightcone halo catalogue."""
    z_n = jnp.asarray(np.linspace(0.04, 1.90, 8) if z_nodes is None else z_nodes, dtype=jnp.float64)
    m_n = jnp.asarray(np.geomspace(1e13, 2.5e15, 16) if m_nodes is None else m_nodes, dtype=jnp.float64)
    c_n = jnp.asarray(np.linspace(1.5, 14.0, 6) if c_nodes is None else c_nodes, dtype=jnp.float64)
    r_g = np.geomspace(1e-2, 40.0, 96) if r_grid is None else np.asarray(r_grid, dtype=np.float64)
    return bfy.halo_table(
        regime.to_s19_params(),
        cosmo,
        z_n,
        m_n,
        c_n,
        proj_cutoff=float(proj_cutoff),
        model="s19",
        r=r_g,
        n_grid=int(n_grid),
    )


def build_s19_table_grid(
    cosmo_ref: theory.Cosmology,
    *,
    omega_m_nodes: np.ndarray | None = None,
    log10_mc_nodes: np.ndarray | None = None,
    theta_ej_nodes: np.ndarray | None = None,
    mu_beta: float = 0.21,
    z_nodes: np.ndarray | None = None,
    m_nodes: np.ndarray | None = None,
    c_nodes: np.ndarray | None = None,
    r_grid: np.ndarray | None = None,
    proj_cutoff: float = 150.0,
    n_grid: int = 512,
) -> S19TableGrid:
    """Build a reusable 3D ``(Omega_m, log10 M_c, theta_ej)`` Schneider19 displacement table grid."""
    om_n = np.linspace(0.24, 0.40, 4) if omega_m_nodes is None else np.asarray(omega_m_nodes, dtype=np.float64)
    mc_n = np.linspace(12.2, 15.2, 7) if log10_mc_nodes is None else np.asarray(log10_mc_nodes, dtype=np.float64)
    te_n = np.linspace(1.6, 7.6, 7) if theta_ej_nodes is None else np.asarray(theta_ej_nodes, dtype=np.float64)
    z_n = np.linspace(0.04, 1.90, 8) if z_nodes is None else np.asarray(z_nodes, dtype=np.float64)
    m_n = np.geomspace(1e13, 2.5e15, 14) if m_nodes is None else np.asarray(m_nodes, dtype=np.float64)
    c_n = np.linspace(1.5, 14.0, 5) if c_nodes is None else np.asarray(c_nodes, dtype=np.float64)
    r_g = np.geomspace(1e-2, 40.0, 64) if r_grid is None else np.asarray(r_grid, dtype=np.float64)

    disp_grid = np.empty(
        (om_n.size, mc_n.size, te_n.size, z_n.size, m_n.size, c_n.size, r_g.size),
        dtype=np.float32,
    )
    s8_ref = float(cosmo_ref.sigma_8) * math.sqrt(float(cosmo_ref.omega_m) / 0.3)

    for i, om in enumerate(om_n):
        c_om = theory.Cosmology(
            omega_m=float(om),
            omega_b=float(cosmo_ref.omega_b),
            h=float(cosmo_ref.h),
            n_s=float(cosmo_ref.n_s),
            sigma_8=s8_ref / math.sqrt(float(om) / 0.3),
            A_s=None,
            w0=float(cosmo_ref.w0),
            m_nu=float(cosmo_ref.m_nu),
        )
        for j, lmc in enumerate(mc_n):
            for k, tej in enumerate(te_n):
                reg = BaryonifyRegime(
                    name=f"grid_{i}_{j}_{k}",
                    label="",
                    log10_mc=float(lmc),
                    theta_ej=float(tej),
                    mu_beta=float(mu_beta),
                )
                tab = build_s19_regime_table(
                    c_om,
                    reg,
                    z_nodes=z_n,
                    m_nodes=m_n,
                    c_nodes=c_n,
                    r_grid=r_g,
                    proj_cutoff=float(proj_cutoff),
                    n_grid=int(n_grid),
                )
                disp_grid[i, j, k] = np.asarray(tab.displacement, dtype=np.float32)

    return S19TableGrid(
        omega_m_nodes=om_n,
        log10_mc_nodes=mc_n,
        theta_ej_nodes=te_n,
        z_nodes=z_n,
        m_nodes=m_n,
        c_nodes=c_n,
        r_grid=r_g,
        displacement_grid=disp_grid,
    )


def build_s25_table(
    cosmo: theory.Cosmology,
    params_override: Mapping[str, float] | None = None,
    *,
    z_nodes: np.ndarray | None = None,
    m_nodes: np.ndarray | None = None,
    c_nodes: np.ndarray | None = None,
    r_grid: np.ndarray | None = None,
    proj_cutoff: float = 150.0,
    n_grid: int = 1024,
) -> bfy.HaloTable:
    """Build a native Schneider et al. (2025) ``model='s25'`` ``HaloTable`` for out-of-family stress tests."""
    params = dict(bfy.S25_PARAMS)
    if params_override is not None:
        params.update({k: float(v) for k, v in params_override.items()})
    params_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in params.items()}
    z_n = jnp.asarray(np.linspace(0.04, 1.90, 8) if z_nodes is None else z_nodes, dtype=jnp.float64)
    m_n = jnp.asarray(np.geomspace(1e13, 2.5e15, 16) if m_nodes is None else m_nodes, dtype=jnp.float64)
    c_n = jnp.asarray(np.linspace(1.5, 14.0, 6) if c_nodes is None else c_nodes, dtype=jnp.float64)
    r_g = np.geomspace(1e-2, 40.0, 96) if r_grid is None else np.asarray(r_grid, dtype=np.float64)
    return bfy.halo_table(
        params_j,
        cosmo,
        z_n,
        m_n,
        c_n,
        proj_cutoff=float(proj_cutoff),
        model="s25",
        r=r_g,
        n_grid=int(n_grid),
    )


def baryonify_lightcone_shells(
    cosmo: theory.Cosmology,
    shells_delta: np.ndarray | jax.Array,
    halos_per_shell: Sequence[ShellHaloCatalog],
    tables_by_regime: Mapping[str, bfy.HaloTable],
    *,
    nside: int,
    epsilon_max: float = 16.0,
    chunk: int = 1 << 20,
    return_jax: bool = False,
) -> dict[str, np.ndarray | jax.Array]:
    """Apply ``narcissus.fields.baryonify.baryonify_shell`` across all regimes sharing CRN ``HaloPairs``.

    Input ``shells_delta`` has shape ``(n_shells, npix)`` with mean ~ 0; mass maps
    ``m = max(1 + delta, 0)`` are baryonified with exact mass conservation and
    converted back to ``delta_bary = m_bary / mean(m_bary) - 1``.

    When ``return_jax=True``, baryonified shells remain on the active JAX device (e.g. H100
    GPU) as ``jax.Array`` stacks of shape ``(n_shells, npix)``, avoiding redundant
    GPU-to-CPU-to-GPU round-trips before downstream lensing projection.
    """
    shells_j = jnp.asarray(shells_delta, dtype=jnp.float64)
    n_shells, npix = shells_j.shape
    regime_names = list(tables_by_regime.keys())
    if return_jax:
        out_lists: dict[str, list[jax.Array]] = {name: [] for name in regime_names}
    else:
        out_np: dict[str, np.ndarray] = {name: np.empty((n_shells, npix), dtype=np.float64) for name in regime_names}

    for s in range(n_shells):
        hc = halos_per_shell[s]
        mass_map_j = jnp.maximum(1.0 + shells_j[s], 0.0)
        mean_m_j = jnp.mean(mass_map_j)
        if hc.mass.size == 0 or float(mean_m_j) <= 0.0:
            for name in regime_names:
                if return_jax:
                    out_lists[name].append(shells_j[s])
                else:
                    out_np[name][s] = np.asarray(shells_j[s], dtype=np.float64)
            continue

        # Compute HaloPairs ONCE per shell and reuse across all S19 feedback regimes!
        pairs = bfy.halo_pairs(
            cosmo,
            int(nside),
            hc.theta,
            hc.phi,
            hc.z,
            hc.mass,
            epsilon_max=float(epsilon_max),
            min_pixels=4,
            chunk=int(chunk),
        )
        z_j = jnp.asarray(hc.z, dtype=jnp.float64)
        M_j = jnp.asarray(hc.mass, dtype=jnp.float64)
        c_j = jnp.asarray(hc.conc, dtype=jnp.float64)

        for name in regime_names:
            table = tables_by_regime[name]
            m_bary_j = bfy.baryonify_shell(mass_map_j, pairs, table, z_j, M_j, c_j)
            d_bary_j = m_bary_j / mean_m_j - 1.0
            if return_jax:
                out_lists[name].append(d_bary_j)
            else:
                out_np[name][s] = np.asarray(d_bary_j, dtype=np.float64)

    if return_jax:
        return {name: jnp.stack(out_lists[name], axis=0) for name in regime_names}
    return out_np


def compute_unit_satellite_ia_maps(
    cosmo: theory.Cosmology,
    chi_edges: np.ndarray,
    z_grid: np.ndarray,
    nz_src: np.ndarray,
    halos_per_shell: Sequence[ShellHaloCatalog],
    *,
    nside: int,
    fp_pixels: np.ndarray,
    f_sat: float = 0.25,
    n_gal_per_arcmin2: float = 8.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit-amplitude (``a_s_eff = 1.0``) 1-halo satellite IA shear maps ``(g1_unit, g2_unit)``.

    Because ``halo_alignments.halo_intrinsic_shear`` is strictly linear in the satellite
    alignment amplitude ``a_s``, scaling the returned maps by ``a_s_eff`` (e.g. drawn from
    Burst 23's empirical Euclid DR1 x DESI DR1 bound ``|a_s,eff| <= 0.0030``) reproduces
    exact 1-halo satellite IA across arbitrary amplitudes without re-drawing NFW satellites.
    """
    chi_ed = np.asarray(chi_edges, dtype=np.float64)
    n_shells = chi_ed.size - 1
    npix = hp.nside2npix(int(nside))
    windows = nbody_shell_windows_from_chi(cosmo, chi_ed)
    w_nz = np.asarray(alignments.shell_nz_weights(windows, z_grid, jnp.asarray(nz_src)), dtype=np.float64)
    n_bins = w_nz.shape[0]

    fp_arr = np.asarray(fp_pixels, dtype=np.int64)
    pix_area_arcmin2 = hp.nside2pixarea(int(nside), degrees=True) * 3600.0
    n_gal_per_bin_fp = float(n_gal_per_arcmin2) * pix_area_arcmin2 * float(fp_arr.size) / float(n_bins)

    sum_g1 = np.zeros((n_bins, npix), dtype=np.float64)
    sum_g2 = np.zeros((n_bins, npix), dtype=np.float64)
    cnt_gal = np.zeros((n_bins, npix), dtype=np.float64)
    key = jax.random.key(int(seed))
    rng = np.random.default_rng(int(seed) + 101)

    for s in range(n_shells):
        hc = halos_per_shell[s]
        if hc.mass.size < 10:
            continue
        w_s = w_nz[:, s]
        if float(np.max(w_s)) < 1e-4:
            continue

        key, k_rad, k_az = jax.random.split(key, 3)
        lgm = jnp.asarray(np.log10(hc.mass), dtype=jnp.float64)
        chi_h = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(hc.z)), dtype=np.float64)

        shell_target = min(float(np.sum(w_s)) * n_gal_per_bin_fp, 250_000.0)
        p_cen, n_sat, _, _ = ha.occupation(lgm, shell_target, float(f_sat), cap=0.98)
        n_sat_np = np.asarray(n_sat, dtype=np.float64)
        k_sat = rng.poisson(np.maximum(n_sat_np, 0.0))
        sat_idx = np.repeat(np.arange(hc.mass.size, dtype=np.int64), k_sat)
        ns = int(sat_idx.size)
        if ns == 0:
            continue

        padded = max(1024, 1 << (ns - 1).bit_length())
        sat_p = np.concatenate([sat_idx, np.zeros(padded - ns, dtype=sat_idx.dtype)])
        zeros_p = jnp.zeros(padded, dtype=jnp.float64)
        s_ra, s_dec, s_e1, s_e2 = (
            np.asarray(v, dtype=np.float64)[:ns]
            for v in ha.place_satellites(
                jnp.asarray(hc.ra[sat_p], dtype=jnp.float64),
                jnp.asarray(hc.dec[sat_p], dtype=jnp.float64),
                jnp.asarray(chi_h[sat_p], dtype=jnp.float64),
                jnp.asarray(hc.r200[sat_p], dtype=jnp.float64),
                jnp.asarray(hc.conc[sat_p], dtype=jnp.float64),
                zeros_p,
                zeros_p,
                jax.random.uniform(k_rad, (padded,), dtype=jnp.float64),
                jax.random.uniform(k_az, (padded,), dtype=jnp.float64),
            )
        )
        g1_sat, g2_sat = ha.halo_intrinsic_shear(
            jnp.asarray(hc.z[sat_idx], dtype=jnp.float64),
            jnp.zeros(ns, dtype=bool),
            jnp.asarray(s_e1, dtype=jnp.float64),
            jnp.asarray(s_e2, dtype=jnp.float64),
            a_c=0.0, a_s=1.0, eta_c=0.0, eta_s=0.0,
        )
        g1_src = np.asarray(g1_sat, dtype=np.float64)
        g2_src = np.asarray(g2_sat, dtype=np.float64)

        th_src = np.radians(90.0 - s_dec)
        ph_src = np.mod(np.radians(s_ra), 2.0 * math.pi)
        pix_src = hp.ang2pix(int(nside), th_src, ph_src)

        for b in range(n_bins):
            wb = float(w_s[b])
            if wb < 1e-4:
                continue
            np.add.at(sum_g1[b], pix_src, wb * g1_src)
            np.add.at(sum_g2[b], pix_src, wb * g2_src)
            np.add.at(cnt_gal[b], pix_src, wb)

    n_gal_pix_bin = max(float(n_gal_per_arcmin2) * pix_area_arcmin2 / float(n_bins), 1.0)
    g1_out = np.zeros((n_bins, npix), dtype=np.float64)
    g2_out = np.zeros((n_bins, npix), dtype=np.float64)
    for b in range(n_bins):
        denom = np.maximum(cnt_gal[b], n_gal_pix_bin)
        g1_out[b] = sum_g1[b] / denom
        g2_out[b] = sum_g2[b] / denom
    return g1_out, g2_out


def compute_ia_shear_maps(
    cosmo: theory.Cosmology,
    shells_delta: np.ndarray,
    chi_edges: np.ndarray,
    z_grid: np.ndarray,
    nz_src: np.ndarray,
    halos_per_shell: Sequence[ShellHaloCatalog],
    *,
    nside: int,
    lmax: int,
    fp_pixels: np.ndarray,
    mode: str,
    a1: float = 0.50,
    bias_ta: float = 1.0,
    a2: float = -0.75,
    eta1: float = 0.0,
    eta2: float = 0.0,
    f_red: float = 0.30,
    f_sat: float = 0.25,
    a_c_red: float = 1.50,
    a_s_red: float = 0.040,
    a_s_blue: float = 0.010,
    n_gal_per_arcmin2: float = 8.5,
    tatt_precomp: tuple[jax.Array, dict[str, jax.Array]] | None = None,
    nthreads: int = 1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spin-2 intrinsic shear maps ``(g1_ia, g2_ia)`` of shape ``(B, npix)``.

    Supported modes:
      - ``"nla"``: linear NLA via ``alignments.intrinsic_convergence`` + ``lensing.kappa_to_shear``
      - ``"delta_nla"``: density-weighted NLA via ``alignments.infusion_intrinsic_shear`` (``a2=0``)
      - ``"infusion_tatt"``: projected-shell infusion TATT via ``alignments.infusion_intrinsic_shear``
      - ``"tatt_1loop"``: 1-loop TATT via ``alignments.tatt_intrinsic_shear_alm``
      - ``"halo_cen_sat"``: halo-based central + satellite IA via ``galaxies.halo_alignments``
        matched to realistic UNIONS red/blue galaxy fractions.

    Returned ``(g1_ia, g2_ia)`` are in the same HEALPix spin-2 convention as
    ``lensing.kappa_to_shear`` (so they add directly to lensing ``(g1, g2)``).
    """
    shells = np.asarray(shells_delta, dtype=np.float64)
    n_shells, npix = shells.shape
    chi_ed = np.asarray(chi_edges, dtype=np.float64)
    windows = nbody_shell_windows_from_chi(cosmo, chi_ed)
    bg = jax.jit(nbody.background)(cosmo)
    z_eff = np.asarray(
        1.0 / bg.a_of_chi(jnp.asarray(0.5 * (chi_ed[:-1] + chi_ed[1:]))) - 1.0,
        dtype=np.float64,
    )
    w_nz = np.asarray(alignments.shell_nz_weights(windows, z_grid, jnp.asarray(nz_src)), dtype=np.float64)
    n_bins = w_nz.shape[0]

    if mode == "nla":
        cpu_dev = jax.devices("cpu")[0]
        c1 = alignments.nla_amplitude(cosmo, jnp.asarray(z_eff), a_ia=a1, eta=eta1)
        ki = alignments.intrinsic_convergence(jnp.asarray(shells), c1, weights=jnp.asarray(w_nz))
        ki_np = np.asarray(ki, dtype=np.float64)
        g1 = np.empty((n_bins, npix), dtype=np.float64)
        g2 = np.empty((n_bins, npix), dtype=np.float64)
        with jax.default_device(cpu_dev):
            w_pix = jnp.full(npix, 4.0 * math.pi / float(npix), dtype=jnp.float64)
            for b in range(n_bins):
                s_b = lensing.kappa_to_shear(
                    jnp.asarray(ki_np[b], dtype=jnp.float64), nside=int(nside), lmax=int(lmax),
                    weights=w_pix, nthreads=int(nthreads),
                )
                g1[b] = np.asarray(s_b[0], dtype=np.float64)
                g2[b] = np.asarray(s_b[1], dtype=np.float64)
        return g1, g2

    if mode in ("delta_nla", "infusion_tatt"):
        cpu_dev = jax.devices("cpu")[0]
        a2_eff = 0.0 if mode == "delta_nla" else float(a2)
        c1, c1d, c2 = alignments.tatt_amplitudes(
            cosmo, jnp.asarray(z_eff), a1=a1, bias_ta=bias_ta, a2=a2_eff, eta1=eta1, eta2=eta2
        )
        # Compute per-shell tidal shear gamma[delta_s] on CPU (ducc0 SHT)
        tidal = np.empty((n_shells, 2, npix), dtype=np.float64)
        with jax.default_device(cpu_dev):
            w_pix = jnp.full(npix, 4.0 * math.pi / float(npix), dtype=jnp.float64)
            for s in range(n_shells):
                ts = lensing.kappa_to_shear(
                    jnp.asarray(shells[s], dtype=jnp.float64), nside=int(nside), lmax=int(lmax),
                    weights=w_pix, nthreads=int(nthreads),
                )
                tidal[s, 0] = np.asarray(ts[0], dtype=np.float64)
                tidal[s, 1] = np.asarray(ts[1], dtype=np.float64)
        # Clip extreme 1-pixel density spikes (> 10) to keep projected product physically stable
        d_clip = jnp.asarray(np.clip(shells, -1.0, 10.0), dtype=jnp.float64)
        g_inf = alignments.infusion_intrinsic_shear(
            d_clip, jnp.asarray(tidal), c1, c1d, c2, weights=jnp.asarray(w_nz)
        )
        g_np = np.asarray(g_inf, dtype=np.float64)
        return g_np[:, 0, :], g_np[:, 1, :]

    if mode == "tatt_1loop":
        cpu_dev = jax.devices("cpu")[0]
        c1, c1d, c2 = alignments.tatt_amplitudes(
            cosmo, jnp.asarray(z_eff), a1=a1, bias_ta=bias_ta, a2=a2, eta1=eta1, eta2=eta2
        )
        with jax.default_device(cpu_dev):
            delta_alm = jnp.stack(
                [sht.map2alm(jnp.asarray(shells[s], dtype=jnp.float64), int(lmax), spin=0, nthreads=int(nthreads)) for s in range(n_shells)],
                axis=0,
            )
        if tatt_precomp is None:
            cls_dd = theory.shell_cls(cosmo, windows, int(lmax))
            k_pt = np.geomspace(1e-4, 50.0, 512)
            pk_pt = theory.linear_matter_power(cosmo, jnp.asarray(k_pt), 0.0)
            basis_pk = alignments.tatt_basis_pk(k_pt, np.asarray(pk_pt, dtype=np.float64))
            basis_pk_np = {k: np.asarray(v, dtype=np.float64) for k, v in basis_pk.items()}
            basis_cls = alignments.tatt_shell_spectra(cosmo, windows, int(lmax), k_pt, basis_pk_np)
        else:
            cls_dd, basis_cls = tatt_precomp
        tatt_latents = jax.random.normal(
            jax.random.key(int(seed)),
            (2, n_shells, (int(lmax) + 1) ** 2),
            dtype=jnp.float64,
        )
        shear_alm = alignments.tatt_intrinsic_shear_alm(
            delta_alm,
            cls_dd,
            basis_cls,
            c1,
            c1d,
            c2,
            tatt_latents,
            weights=jnp.asarray(w_nz),
        )
        shear_alm_np = np.asarray(shear_alm)
        g1 = np.empty((n_bins, npix), dtype=np.float64)
        g2 = np.empty((n_bins, npix), dtype=np.float64)
        with jax.default_device(cpu_dev):
            for b in range(n_bins):
                gm = sht.alm2map(jnp.asarray(shear_alm_np[b]), int(nside), lmax=int(lmax), spin=2, nthreads=int(nthreads))
                g1[b] = np.asarray(gm[0], dtype=np.float64)
                g2[b] = np.asarray(gm[1], dtype=np.float64)
        return g1, g2

    if mode == "halo_cen_sat":
        cpu_dev = jax.devices("cpu")[0]
        # Populate centrals + NFW satellites on the collapsed halos of each shell using
        # narcissus.galaxies.halo_alignments, with realistic UNIONS red/blue fractions.
        fp_arr = np.asarray(fp_pixels, dtype=np.int64)
        pix_area_arcmin2 = hp.nside2pixarea(int(nside), degrees=True) * 3600.0
        n_gal_per_bin_fp = float(n_gal_per_arcmin2) * pix_area_arcmin2 * float(fp_arr.size) / float(n_bins)

        sum_g1 = np.zeros((n_bins, npix), dtype=np.float64)
        sum_g2 = np.zeros((n_bins, npix), dtype=np.float64)
        cnt_gal = np.zeros((n_bins, npix), dtype=np.float64)
        key = jax.random.key(int(seed))
        rng = np.random.default_rng(int(seed) + 17)

        for s in range(n_shells):
            hc = halos_per_shell[s]
            if hc.mass.size < 10:
                continue
            w_s = w_nz[:, s]
            if float(np.max(w_s)) < 1e-4:
                continue

            with jax.default_device(cpu_dev):
                ts = lensing.kappa_to_shear(
                    jnp.asarray(shells[s], dtype=jnp.float64), nside=int(nside), lmax=int(lmax),
                    weights=jnp.full(npix, 4.0 * math.pi / float(npix), dtype=jnp.float64), nthreads=int(nthreads),
                )
            g1_h = np.asarray(ts[0], dtype=np.float64)[hc.pix]
            g2_h = np.asarray(ts[1], dtype=np.float64)[hc.pix]
            g_mag = np.sqrt(g1_h * g1_h + g2_h * g2_h + 1e-12)
            # Match tidal_central_unit sign convention: t_hat = -(g1 + i g2) / |g|
            u1_c = 0.30 * 0.45 * (-g1_h / g_mag)
            u2_c = 0.30 * 0.45 * (-g2_h / g_mag)

            key, k_rad, k_az = jax.random.split(key, 3)
            lgm = jnp.asarray(np.log10(hc.mass), dtype=jnp.float64)
            chi_np = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(hc.z)), dtype=np.float64)

            shell_target = min(float(np.sum(w_s)) * n_gal_per_bin_fp, 250_000.0)
            p_cen, n_sat, _, _ = ha.occupation(lgm, shell_target, float(f_sat), cap=0.98)
            p_cen_np = np.asarray(p_cen, dtype=np.float64)
            n_sat_np = np.asarray(n_sat, dtype=np.float64)
            cen_idx = np.flatnonzero(rng.uniform(0.0, 1.0, size=hc.mass.size) < p_cen_np).astype(np.int64)
            k_sat = rng.poisson(np.maximum(n_sat_np, 0.0))
            sat_idx = np.repeat(np.arange(hc.mass.size, dtype=np.int64), k_sat)
            ns = int(sat_idx.size)
            eps_c = u1_c[cen_idx] + 1j * u2_c[cen_idx]
            emax = (1.0 - 0.15) / (1.0 + 0.15)
            eps_c = np.where(np.abs(eps_c) > emax, eps_c * emax / np.maximum(np.abs(eps_c), emax), eps_c)
            if ns > 0:
                padded = max(1024, 1 << (ns - 1).bit_length())
                sat_p = np.concatenate([sat_idx, np.zeros(padded - ns, dtype=sat_idx.dtype)])
                s_ra, s_dec, s_e1, s_e2 = (
                    np.asarray(v, dtype=np.float64)[:ns]
                    for v in ha.place_satellites(
                        jnp.asarray(hc.ra[sat_p], dtype=jnp.float64),
                        jnp.asarray(hc.dec[sat_p], dtype=jnp.float64),
                        jnp.asarray(chi_np[sat_p], dtype=jnp.float64),
                        jnp.asarray(hc.r200[sat_p], dtype=jnp.float64),
                        jnp.asarray(hc.conc[sat_p], dtype=jnp.float64),
                        jnp.asarray(u1_c[sat_p], dtype=jnp.float64),
                        jnp.asarray(u2_c[sat_p], dtype=jnp.float64),
                        jax.random.uniform(k_rad, (padded,), dtype=jnp.float64),
                        jax.random.uniform(k_az, (padded,), dtype=jnp.float64),
                    )
                )
            else:
                s_ra = s_dec = s_e1 = s_e2 = np.empty(0, dtype=np.float64)
            host_idx = np.concatenate([cen_idx, sat_idx])
            n_src = int(host_idx.size)
            if n_src == 0:
                continue
            src_z = jnp.asarray(hc.z[host_idx], dtype=jnp.float64)
            src_cen = jnp.asarray(np.concatenate([np.ones(cen_idx.size, bool), np.zeros(ns, bool)]))
            src_u1 = jnp.asarray(np.concatenate([eps_c.real, s_e1]), dtype=jnp.float64)
            src_u2 = jnp.asarray(np.concatenate([eps_c.imag, s_e2]), dtype=jnp.float64)
            src_ra = np.concatenate([hc.ra[cen_idx], s_ra])
            src_dec = np.concatenate([hc.dec[cen_idx], s_dec])

            # Realistic UNIONS red/blue split: red centrals & satellites carry strong IA, blue carry weak satellite IA
            is_red = rng.uniform(0.0, 1.0, size=n_src) < float(f_red)
            g1_red, g2_red = ha.halo_intrinsic_shear(
                src_z, src_cen, src_u1, src_u2,
                a_c=float(a_c_red), a_s=float(a_s_red), eta_c=float(eta1), eta_s=0.0,
            )
            g1_blu, g2_blu = ha.halo_intrinsic_shear(
                src_z, src_cen, src_u1, src_u2,
                a_c=0.0, a_s=float(a_s_blue), eta_c=0.0, eta_s=0.0,
            )
            g1_src = np.where(is_red, np.asarray(g1_red), np.asarray(g1_blu))
            g2_src = np.where(is_red, np.asarray(g2_red), np.asarray(g2_blu))

            th_src = np.radians(90.0 - src_dec)
            ph_src = np.mod(np.radians(src_ra), 2.0 * math.pi)
            pix_src = hp.ang2pix(int(nside), th_src, ph_src)

            # Distribute shell galaxies across tomographic source bins proportionally to w_nz[b, s]
            for b in range(n_bins):
                wb = float(w_s[b])
                if wb < 1e-4:
                    continue
                np.add.at(sum_g1[b], pix_src, wb * g1_src)
                np.add.at(sum_g2[b], pix_src, wb * g2_src)
                np.add.at(cnt_gal[b], pix_src, wb)

        # Normalize by true expected survey galaxy count per pixel per bin (hosted halo galaxies + unhosted field)
        # so pixels with few hosted galaxies smoothly dilute by the unhosted field fraction.
        n_gal_pix_bin = max(float(n_gal_per_arcmin2) * pix_area_arcmin2 / float(n_bins), 1.0)
        g1_out = np.zeros((n_bins, npix), dtype=np.float64)
        g2_out = np.zeros((n_bins, npix), dtype=np.float64)
        for b in range(n_bins):
            denom = np.maximum(cnt_gal[b], n_gal_pix_bin)
            g1_out[b] = sum_g1[b] / denom
            g2_out[b] = sum_g2[b] / denom
        return g1_out, g2_out

    if mode == "halo_dr1_desi_empirical":
        # Burst 23 empirical Euclid DR1 x DESI DR1 model: 2-halo NLA + empirically bounded
        # 1-halo UNIONS-mix satellite alignment (|a_s,eff| <= 0.0030, f_red=0.25, f_sat=0.25).
        g1_nla, g2_nla = compute_ia_shear_maps(
            cosmo, shells, chi_ed, z_grid, nz_src, halos_per_shell,
            nside=nside, lmax=lmax, fp_pixels=fp_pixels, mode="nla",
            a1=a1, eta1=eta1, nthreads=nthreads, seed=seed,
        )
        a_s_eff = float(f_red) * float(a_s_red) + (1.0 - float(f_red)) * float(a_s_blue)
        g1_u, g2_u = compute_unit_satellite_ia_maps(
            cosmo, chi_ed, z_grid, nz_src, halos_per_shell,
            nside=nside, fp_pixels=fp_pixels, f_sat=f_sat,
            n_gal_per_arcmin2=n_gal_per_arcmin2, seed=seed,
        )
        return g1_nla + a_s_eff * g1_u, g2_nla + a_s_eff * g2_u

    raise ValueError(f"Unknown IA stress mode: {mode!r}")


def nbody_shell_windows_from_chi(
    cosmo: theory.Cosmology,
    chi_edges: np.ndarray,
    *,
    n_nodes: int = 32,
) -> list[theory.RadialWindow]:
    """Build top-hat ``RadialWindow`` objects matching ``chi_edges``."""
    from narcissus.fields import nbody

    return nbody.shell_windows(cosmo, chi_edges, n_nodes=int(n_nodes))


def summarize_observable_residuals(
    vecs_stress: np.ndarray,
    vecs_control: np.ndarray,
    *,
    slice_cl_kk: slice = slice(0, 42),
    slice_peaks: slice = slice(74, 110),
    slice_l1: slice = slice(110, 158),
) -> dict[str, dict[str, float]]:
    """Compute paired CRN fractional and SNR-normalized residuals in C_ell, kappa peaks, and wavelet L1."""
    vs = np.asarray(vecs_stress, dtype=np.float64)
    vc = np.asarray(vecs_control, dtype=np.float64)
    diff = vs - vc

    out: dict[str, dict[str, float]] = {}
    for name, sl in (("cl_kk", slice_cl_kk), ("kappa_peaks", slice_peaks), ("wavelet_l1", slice_l1)):
        d_sub = diff[:, sl]
        c_sub = vc[:, sl]
        mean_c = np.mean(c_sub, axis=0)
        std_c = np.maximum(np.std(c_sub, axis=0, ddof=1), 1e-12)
        mean_d = np.mean(d_sub, axis=0)
        frac = mean_d / np.where(np.abs(mean_c) > 1e-12, np.abs(mean_c), 1.0)
        z_vec = mean_d / std_c
        # Multivariate chi^2 / SNR of the mean shift using diagonalized/regularized covariance
        cov = np.cov(c_sub, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        reg = 1e-4 * np.mean(np.diag(cov)) * np.eye(cov.shape[0])
        chi2_shift = float(mean_d @ np.linalg.solve(cov + reg, mean_d))
        out[name] = {
            "mean_frac_shift": float(np.mean(frac)),
            "max_abs_frac_shift": float(np.max(np.abs(frac))),
            "rms_z_shift": float(np.sqrt(np.mean(z_vec**2))),
            "max_abs_z_shift": float(np.max(np.abs(z_vec))),
            "single_mock_snr": float(math.sqrt(max(chi2_shift, 0.0))),
            "per_bin_frac_shift": [float(x) for x in frac],
            "per_bin_z_shift": [float(x) for x in z_vec],
        }
    return out
