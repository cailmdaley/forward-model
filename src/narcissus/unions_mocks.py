"""Full-sky UNIONS 3x2pt systematics-injected mock engine inside `narcissus`.

Connects `narcissus.lognormal`, `narcissus.lensing`, `narcissus.sht`,
`narcissus.catalog`, `narcissus.transfer`, and `narcissus.surveys.unions_sky`
into a fast, modular 3x2pt mock generator producing:
- Correlated lognormal matter shells and Born convergence/shear fields
- Biased + magnified + survey-property-modulated lens density maps (with
  realistic photo-z scatter support for River 2's `frostz` / LSx lenses)
- Source shear maps / catalogues on the exact UNIONS footprint with:
  * Cosmological shear (with optional Seitz-Schneider reduced shear)
  * Realistic per-pixel shape noise matched to UNIONS weights
  * Multi-term PSF leakage (alpha * e_PSF + beta * de_PSF + eta * q_PSF + gamma4 * m4_PSF)
  * Optional tile/exposure-coherent additive B-mode & variance-excess mechanisms
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus import lensing, lognormal, sht
from narcissus.surveys.unions_sky import HealpixSkyConditions


@dataclass(frozen=True)
class PsfSystematicsParams:
    """Spin-2 PSF leakage and additive systematic parameters for UNIONS mocks."""

    alpha: float = 0.0
    beta: float = 0.0
    eta: float = 0.0
    gamma_m4: float = 0.0
    # Optional anisotropic 4th-moment (M4) coefficients; default to `gamma_m4` when None
    gamma_m41: float | None = None
    gamma_m42: float | None = None
    # When True, use `star_dg1_wiener`/`star_dg2_wiener` maps if present in `sky.maps`
    use_wiener_star_dg: bool = False
    c1: float = 0.0
    c2: float = 0.0
    # Optional extra additive B-mode / coherent exposure-scale systematic RMS
    additive_b_rms: float = 0.0
    additive_b_ell_peak: float = 300.0
    additive_b_ell_width: float = 200.0
    # Optional multiplicative variance inflation on shape noise (1.0 = nominal)
    noise_var_scale: float = 1.0


@dataclass(frozen=True)
class WienerSpin2Result:
    """Output of spin-2 harmonic/hybrid Wiener filtering on a masked HEALPix footprint."""

    e1_wiener: np.ndarray  # filtered component 1 on footprint pixels
    e2_wiener: np.ndarray  # filtered component 2 on footprint pixels
    w_ell_e: np.ndarray  # E-mode Wiener filter transfer function, shape (lmax + 1,)
    w_ell_b: np.ndarray  # B-mode Wiener filter transfer function, shape (lmax + 1,)
    noise_cl_e: float  # estimated high-ell white-noise floor in E
    noise_cl_b: float  # estimated high-ell white-noise floor in B
    var_raw: float  # pixel variance of raw input map on footprint
    var_wiener: float  # pixel variance of Wiener-filtered map on footprint
    cov_wiener_raw: float  # pixel covariance Cov(wiener, raw) on footprint
    signal_var_fraction: float  # cov_wiener_raw / var_raw (~ effective beta_1pt / beta_2pt)


def _boxcar_smooth(arr: np.ndarray, width: int) -> np.ndarray:
    """Reflect-padded boxcar smoothing for 1D angular power spectra."""
    w = max(int(width), 1)
    if w <= 1 or arr.size <= 2:
        return arr.copy()
    half = w // 2
    padded = np.pad(arr, (half, w - 1 - half), mode="edge")
    cs = np.cumsum(np.insert(padded, 0, 0.0))
    return (cs[w:] - cs[:-w]) / float(w)


def wiener_filter_spin2_map(
    e1_fp: np.ndarray,
    e2_fp: np.ndarray,
    fp: np.ndarray,
    *,
    nside: int,
    lmax: int = 2048,
    pixel_weights: np.ndarray | None = None,
    noise_ell_range: tuple[int, int] = (1200, 1900),
    smooth_width: int = 31,
    qsign: float = -1.0,
    usign: float = 1.0,
) -> WienerSpin2Result:
    """Harmonic/pixel-weighted spin-2 Wiener filter separating physical PSF residuals from star noise.

    Given noisy per-pixel star PSF-residual maps `(e1_fp, e2_fp)` on footprint pixels `fp`,
    estimates the white-noise floor `(N_ell^E, N_ell^B)` from high multipoles `noise_ell_range`,
    constructs smooth spin-2 harmonic Wiener weights
    `W_ell^{E,B} = max(C_ell^{obs} - N_ell, 0) / C_ell^{obs}`, and transforms back to footprint
    pixels. When `pixel_weights` (e.g. normalized `star_count`) is supplied, applies linear
    normalized pixel pre-weighting (`clip(w_pix / mean(w_pix), 0.0, 4.0)`) before the harmonic
    transform and divides back by the mean footprint weight to suppress low-star-count spikes.
    """
    e1_raw = np.where(np.isfinite(e1_fp), np.asarray(e1_fp, dtype=np.float64), 0.0)
    e2_raw = np.where(np.isfinite(e2_fp), np.asarray(e2_fp, dtype=np.float64), 0.0)
    e1_c = e1_raw - float(np.mean(e1_raw))
    e2_c = e2_raw - float(np.mean(e2_raw))

    npix = hp.nside2npix(int(nside))
    q = np.zeros(npix, dtype=np.float64)
    u = np.zeros(npix, dtype=np.float64)

    if pixel_weights is not None:
        pw = np.asarray(pixel_weights, dtype=np.float64)
        pw = np.where(np.isfinite(pw) & (pw > 0.0), pw, 0.0)
        pos = pw > 0.0
        mean_pw = float(np.mean(pw[pos])) if np.any(pos) else 1.0
        # Normalized inverse-variance weight (sqrt-damped so zero-star pixels don't blow up)
        w_norm = np.clip(pw / max(mean_pw, 1e-12), 0.0, 4.0)
        q[fp] = qsign * e1_c * w_norm
        u[fp] = usign * e2_c * w_norm
    else:
        w_norm = None
        q[fp] = qsign * e1_c
        u[fp] = usign * e2_c

    alm_e, alm_b = hp.map2alm_spin([q, u], 2, lmax=lmax)
    cl_e = hp.alm2cl(alm_e)
    cl_b = hp.alm2cl(alm_b)

    l_lo, l_hi = int(noise_ell_range[0]), min(int(noise_ell_range[1]), lmax)
    if l_hi <= l_lo:
        l_lo = max(2, int(0.6 * lmax))
        l_hi = lmax
    noise_e = float(np.median(cl_e[l_lo : l_hi + 1]))
    noise_b = float(np.median(cl_b[l_lo : l_hi + 1]))

    cl_e_sm = _boxcar_smooth(cl_e, smooth_width)
    cl_b_sm = _boxcar_smooth(cl_b, smooth_width)

    w_ell_e = np.clip((cl_e_sm - noise_e) / np.maximum(cl_e_sm, 1e-30), 0.0, 1.0)
    w_ell_b = np.clip((cl_b_sm - noise_b) / np.maximum(cl_b_sm, 1e-30), 0.0, 1.0)
    w_ell_e[:2] = 0.0
    w_ell_b[:2] = 0.0

    alm_e_w = hp.almxfl(alm_e, w_ell_e)
    alm_b_w = hp.almxfl(alm_b, w_ell_b)
    q_w, u_w = hp.alm2map_spin([alm_e_w, alm_b_w], int(nside), 2, lmax)

    e1_w = qsign * q_w[fp]
    e2_w = usign * u_w[fp]
    if w_norm is not None:
        # Undo mean-weight scale factor on footprint without amplifying zero-star noise
        mean_w = float(np.mean(w_norm))
        if mean_w > 0.0:
            e1_w = e1_w / mean_w
            e2_w = e2_w / mean_w

    var_raw = 0.5 * float(np.mean(e1_c**2) + np.mean(e2_c**2))
    var_w = 0.5 * float(np.mean(e1_w**2) + np.mean(e2_w**2))
    cov_wr = 0.5 * float(np.mean(e1_w * e1_c) + np.mean(e2_w * e2_c))
    sig_frac = cov_wr / max(var_raw, 1e-30)

    return WienerSpin2Result(
        e1_wiener=e1_w,
        e2_wiener=e2_w,
        w_ell_e=w_ell_e,
        w_ell_b=w_ell_b,
        noise_cl_e=noise_e,
        noise_cl_b=noise_b,
        var_raw=var_raw,
        var_wiener=var_w,
        cov_wiener_raw=cov_wr,
        signal_var_fraction=sig_frac,
    )


def healpix_pixel_aspect_ratios(nside: int, pix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(h_NS_arcmin, w_EW_arcmin, h_NS / w_EW)` for RING HEALPix pixels."""
    bnd = hp.boundaries(int(nside), np.asarray(pix, dtype=np.int64), step=1)
    z = np.clip(bnd[:, 2, :], -1.0, 1.0)
    th = np.arccos(z)
    ph = np.arctan2(bnd[:, 1, :], bnd[:, 0, :])
    h_ns = np.degrees(th.max(axis=1) - th.min(axis=1)) * 60.0
    th_c, ph_c = hp.pix2ang(int(nside), np.asarray(pix, dtype=np.int64))
    dph = (ph - ph_c[:, None] + math.pi) % (2.0 * math.pi) - math.pi
    w_ew = np.degrees((dph.max(axis=1) - dph.min(axis=1)) * np.sin(th_c)) * 60.0
    return h_ns, w_ew, h_ns / np.maximum(w_ew, 1e-12)


@dataclass(frozen=True)
class LensBinSpec:
    """Specification for one 3x2pt lens tomographic bin (e.g. frostz / LSx)."""

    name: str
    nz_shells: np.ndarray  # weights over matter shells, shape (n_shells,)
    bias: float = 1.5
    alpha_mag: float = 0.4  # 5s - 2 magnification coefficient (s = 0.48 -> 0.4)
    nbar_arcmin2: float = 0.5
    # Optional linear survey-property modulation: delta_obs = delta_true + sum_k c_k * (S_k - mean) / std
    sp_coeffs: Mapping[str, float] | None = None
    photoz_scatter: float = 0.0  # Gaussian sigma_z / (1 + z) applied to shell n(z)


@dataclass(frozen=True)
class Unions3x2ptMock:
    """Outputs of one full-sky / UNIONS-footprint 3x2pt mock realisation."""

    nside: int
    lmax: int
    footprint_pixels: np.ndarray
    # Source bin shear maps on footprint pixels: shape (n_source_bins, n_fp)
    e1_fp: np.ndarray
    e2_fp: np.ndarray
    # Pure cosmological signal on footprint pixels: shape (n_source_bins, n_fp)
    g1_cosmo_fp: np.ndarray
    g2_cosmo_fp: np.ndarray
    # Injected systematic shear on footprint pixels: shape (n_source_bins, n_fp)
    e1_sys_fp: np.ndarray
    e2_sys_fp: np.ndarray
    # Lens overdensity maps on footprint pixels: shape (n_lens_bins, n_fp)
    lens_delta_fp: np.ndarray
    lens_delta_cosmo_fp: np.ndarray


def apply_photoz_scatter_to_shells(
    z_eff: np.ndarray,
    nz_true: np.ndarray,
    sigma_z0: float,
) -> np.ndarray:
    """Convolve a shell-binned `n(z)` with Gaussian photo-z scatter `sigma_z0 * (1 + z)`."""
    if sigma_z0 <= 0.0:
        w = np.asarray(nz_true, dtype=np.float64)
        return w / np.maximum(np.sum(w), 1e-12)
    z = np.asarray(z_eff, dtype=np.float64)
    nz = np.asarray(nz_true, dtype=np.float64)
    sig = sigma_z0 * (1.0 + z[:, None])
    kernel = np.exp(-0.5 * ((z[None, :] - z[:, None]) / np.maximum(sig, 1e-4)) ** 2)
    kernel /= np.maximum(np.sum(kernel, axis=1, keepdims=True), 1e-12)
    out = nz @ kernel
    return out / np.maximum(np.sum(out), 1e-12)


def generate_correlated_lightcone(
    shell_cls: jax.Array,
    z_eff: jax.Array,
    w_lens: jax.Array,
    chi: jax.Array,
    h_over_h0: jax.Array,
    omega_m0: float,
    source_nz: jax.Array,
    *,
    nside: int,
    lmax: int,
    key: jax.Array,
    ncorr: int = 3,
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Generate correlated lognormal matter shells and Born source convergence maps.

    Returns `(deltas, kappa_sources)` with shapes `(n_shells, npix)` and
    `(n_source_bins, npix)`.
    """
    n_shells = int(shell_cls.shape[0])
    n_lat = 2 * sht.nalm(lmax) - (lmax + 1)
    latents = jax.random.normal(key, (n_shells, n_lat), dtype=shell_cls.dtype)
    deltas = lognormal.lognormal_shells(
        shell_cls,
        latents,
        nside=nside,
        lmax=lmax,
        ncorr=ncorr,
        nthreads=nthreads,
    )
    born = lensing.born_lensing(
        deltas,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        omega_m0,
        nz_weights=source_nz,
        return_shells=False,
    )
    kappa = born.kappa_sources
    if kappa.ndim == 1:
        kappa = kappa[None, :]
    return deltas, kappa


def synthesize_unions_3x2pt_mock(
    deltas: np.ndarray | jax.Array,
    kappa_sources: np.ndarray | jax.Array,
    sky: HealpixSkyConditions,
    *,
    lens_bins: Sequence[LensBinSpec] = (),
    kappa_lenses: np.ndarray | jax.Array | None = None,
    z_eff: np.ndarray | None = None,
    psf_sys: PsfSystematicsParams | Sequence[PsfSystematicsParams] = PsfSystematicsParams(),
    lmax: int,
    seed: int = 0,
    nthreads: int = 1,
    qsign: float = -1.0,
    usign: float = 1.0,
) -> Unions3x2ptMock:
    """Project lightcone matter/convergence fields onto UNIONS sky conditions with systematics.

    Uses the exact UNIONS footprint (`sky.footprint_pixels`), per-pixel shape noise
    (`sky.maps["sigma_e1_pix"]`, `sky.maps["sigma_e2_pix"]`), and PSF/survey-property
    templates from `sky.maps`.

    Sign convention: `(Q, U) = (qsign * e1, usign * e2)` matching `unions_shear_systematics`
    (`qsign=-1, usign=+1` for UNIONS/DES IAU convention).
    """
    rng = np.random.default_rng(int(seed))
    nside = int(sky.nside)
    fp = sky.footprint_pixels
    n_fp = fp.size

    kap_np = np.asarray(kappa_sources, dtype=np.float64)
    if kap_np.ndim == 1:
        kap_np = kap_np[None, :]
    n_src = kap_np.shape[0]
    deltas_np = np.asarray(deltas, dtype=np.float64)

    if isinstance(psf_sys, PsfSystematicsParams):
        sys_list = [psf_sys] * n_src
    else:
        sys_list = list(psf_sys)
        if len(sys_list) != n_src:
            raise ValueError(f"Expected {n_src} PsfSystematicsParams, got {len(sys_list)}")

    # Pre-extract UNIONS PSF templates on footprint pixels
    def _fp_template(name: str) -> np.ndarray:
        if name not in sky.maps:
            return np.zeros(n_fp, dtype=np.float64)
        arr = np.asarray(sky.maps[name][fp], dtype=np.float64)
        return np.where(np.isfinite(arr), arr, 0.0)

    psf_e1 = _fp_template("psf_e1")
    psf_e2 = _fp_template("psf_e2")
    star_dg1 = _fp_template("star_dg1")
    star_dg2 = _fp_template("star_dg2")
    star_dg1_w = _fp_template("star_dg1_wiener") if "star_dg1_wiener" in sky.maps else star_dg1
    star_dg2_w = _fp_template("star_dg2_wiener") if "star_dg2_wiener" in sky.maps else star_dg2
    psf_q1 = _fp_template("psf_q1")
    psf_q2 = _fp_template("psf_q2")
    m41 = _fp_template("star_m41_psf")
    m42 = _fp_template("star_m42_psf")

    sig_e1 = _fp_template("sigma_e1_pix")
    sig_e2 = _fp_template("sigma_e2_pix")
    if np.all(sig_e1 == 0.0):
        sig_e1 = _fp_template("sigma_shape_pix")
        sig_e2 = sig_e1

    e1_fp = np.zeros((n_src, n_fp), dtype=np.float64)
    e2_fp = np.zeros((n_src, n_fp), dtype=np.float64)
    g1_cosmo_fp = np.zeros((n_src, n_fp), dtype=np.float64)
    g2_cosmo_fp = np.zeros((n_src, n_fp), dtype=np.float64)
    e1_sys_fp = np.zeros((n_src, n_fp), dtype=np.float64)
    e2_sys_fp = np.zeros((n_src, n_fp), dtype=np.float64)

    for b in range(n_src):
        # Convert convergence map -> pure E-mode shear map (Q, U) via narcissus/healpy SHT
        kap_alm = lensing.kappa_to_alm(
            jnp.asarray(kap_np[b]), lmax=lmax, nthreads=nthreads
        )
        sh_alm = lensing.kappa_alm_to_shear_alm(kap_alm, lmax=lmax)
        qu_map = np.asarray(
            sht.alm2map(sh_alm, nside=nside, lmax=lmax, spin=2, nthreads=nthreads),
            dtype=np.float64,
        )
        # Convert (Q, U) to (g1, g2) in the catalogue spin-2 convention
        g1 = qsign * qu_map[0, fp]
        g2 = usign * qu_map[1, fp]
        g1_cosmo_fp[b] = g1
        g2_cosmo_fp[b] = g2

        sp = sys_list[b]
        dg1_use = star_dg1_w if sp.use_wiener_star_dg else star_dg1
        dg2_use = star_dg2_w if sp.use_wiener_star_dg else star_dg2
        gm41 = sp.gamma_m4 if sp.gamma_m41 is None else sp.gamma_m41
        gm42 = sp.gamma_m4 if sp.gamma_m42 is None else sp.gamma_m42
        s1 = (
            sp.c1
            + sp.alpha * psf_e1
            + sp.beta * dg1_use
            + sp.eta * psf_q1
            + gm41 * m41
        )
        s2 = (
            sp.c2
            + sp.alpha * psf_e2
            + sp.beta * dg2_use
            + sp.eta * psf_q2
            + gm42 * m42
        )

        # Optional coherent additive B-mode systematic field
        if sp.additive_b_rms > 0.0:
            ell = np.arange(lmax + 1, dtype=np.float64)
            cl_b = np.exp(
                -0.5 * ((ell - sp.additive_b_ell_peak) / max(sp.additive_b_ell_width, 10.0)) ** 2
            )
            cl_b[:2] = 0.0
            var_raw = np.sum((2.0 * ell + 1.0) / (4.0 * math.pi) * cl_b)
            if var_raw > 0.0:
                cl_b *= (2.0 * sp.additive_b_rms**2) / var_raw
                # Pure B-mode alm drawn deterministically from `rng` (avoids global np.random)
                n_alm = hp.Alm.getsize(lmax)
                alm_e = np.zeros(n_alm, dtype=np.complex128)
                ell_alm, m_alm = hp.Alm.getlm(lmax)
                sig_alm = np.sqrt(np.maximum(cl_b[ell_alm], 0.0))
                re = rng.normal(0.0, 1.0, size=n_alm)
                im = rng.normal(0.0, 1.0, size=n_alm)
                alm_b = np.where(
                    m_alm == 0,
                    sig_alm * re + 0.0j,
                    sig_alm * (re + 1.0j * im) / math.sqrt(2.0),
                )
                q_b, u_b = hp.alm2map_spin([alm_e, alm_b], nside, 2, lmax)
                s1 = s1 + qsign * q_b[fp]
                s2 = s2 + usign * u_b[fp]

        e1_sys_fp[b] = s1
        e2_sys_fp[b] = s2

        noise_scale = math.sqrt(max(sp.noise_var_scale, 0.0))
        n1 = rng.normal(0.0, noise_scale * sig_e1)
        n2 = rng.normal(0.0, noise_scale * sig_e2)

        e1_fp[b] = g1 + s1 + n1
        e2_fp[b] = g2 + s2 + n2

    # Lens galaxy overdensity maps: linear bias + magnification + survey-property modulation + shot noise
    n_lens = len(lens_bins)
    lens_delta_fp = np.zeros((n_lens, n_fp), dtype=np.float64)
    lens_delta_cosmo_fp = np.zeros((n_lens, n_fp), dtype=np.float64)
    pix_area_arcmin2 = float(hp.nside2pixarea(nside, degrees=True)) * 3600.0

    for i, lb in enumerate(lens_bins):
        w_sh = np.asarray(lb.nz_shells, dtype=np.float64)
        if z_eff is not None and lb.photoz_scatter > 0.0:
            w_sh = apply_photoz_scatter_to_shells(z_eff, w_sh, lb.photoz_scatter)
        else:
            w_sh = w_sh / np.maximum(np.sum(w_sh), 1e-12)

        delta_m_fp = np.tensordot(w_sh, deltas_np[:, fp], axes=(0, 0))
        delta_cosmo = lb.bias * delta_m_fp

        # Add magnification bias using lens-plane convergence when supplied
        if lb.alpha_mag != 0.0:
            if kappa_lenses is not None:
                kap_l_arr = np.asarray(kappa_lenses, dtype=np.float64)
                if kap_l_arr.ndim == 1:
                    kap_l_arr = kap_l_arr[None, :]
                kap_l = kap_l_arr[min(i, kap_l_arr.shape[0] - 1), fp]
                delta_cosmo = delta_cosmo + lb.alpha_mag * kap_l
            elif n_src > 0:
                kap_l = kap_np[min(i, n_src - 1), fp]
                delta_cosmo = delta_cosmo + lb.alpha_mag * kap_l

        lens_delta_cosmo_fp[i] = delta_cosmo

        delta_sys = np.zeros(n_fp, dtype=np.float64)
        if lb.sp_coeffs:
            for sp_name, coeff in lb.sp_coeffs.items():
                if sp_name in sky.maps:
                    s_val = _fp_template(sp_name)
                    sd = float(np.std(s_val))
                    if sd > 0.0:
                        delta_sys += float(coeff) * (s_val - float(np.mean(s_val))) / sd

        # Poisson shot noise around expected mean count per pixel
        n_exp = max(lb.nbar_arcmin2 * pix_area_arcmin2, 1e-3)
        lam = np.maximum(n_exp * (1.0 + delta_cosmo + delta_sys), 0.0)
        counts = rng.poisson(lam).astype(np.float64)
        mean_c = float(np.mean(counts))
        lens_delta_fp[i] = (counts / mean_c - 1.0) if mean_c > 0.0 else 0.0

    return Unions3x2ptMock(
        nside=nside,
        lmax=lmax,
        footprint_pixels=fp,
        e1_fp=e1_fp,
        e2_fp=e2_fp,
        g1_cosmo_fp=g1_cosmo_fp,
        g2_cosmo_fp=g2_cosmo_fp,
        e1_sys_fp=e1_sys_fp,
        e2_sys_fp=e2_sys_fp,
        lens_delta_fp=lens_delta_fp,
        lens_delta_cosmo_fp=lens_delta_cosmo_fp,
    )
