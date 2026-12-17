"""Physical `psf_true` simulation: atmospheric phase screens, optics, chromaticity, and DCR.

Models the true physical PSF entering a ground-based telescope (distinct from the fitted
`psf_model`):
1. Multi-layer frozen-flow von Kármán atmospheric phase screens (`GalSim AtmosphericScreen`
   + `SecondKick`), split into free atmosphere (Els et al. 2009 Maunakea 13N profile scaled
   to MASS seeing), ground layer (DIMM minus MASS), and optional dome/mirror layer, with
   line-of-sight airmass scaling and Bufton (1973) wind speeds projected onto the sky plane.
2. Chromatic wavelength sampling (`WavelengthSampler`) and differential chromatic
   refraction (`DcrPhotonOp`) displacing photons toward the local zenith.
3. Field-dependent Noll Zernike optical aberrations (`OpticalScreen`), per-night piston and
   tilt, per-CCD defocus, and detector charge diffusion.
4. Optional anisotropic zenith-directed PSF elongation scaling as $\\tan^2 z$, and one
   reduced shear per exposure (`PhysicalPsfConfig.exposure_ellipticity`, in the
   `(+west, +north)` sky frame) for guiding and tracking errors.

`PhysicalPsfField` conforms to `narcissus.contracts.PsfField` (`includes_pixel=True`,
`StampOrigin.TRUE_CENTER`, unit-sum postage stamps).

Not differentiable: photon-shooting GalSim phase-screen simulation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
import zlib

import numpy as np

from narcissus.contracts import PsfStamp, RenderMode, StampOrigin

__all__ = [
    "AtmosphereConfig",
    "AtmosphereLayer",
    "GriddedPsfField",
    "OpticsConfig",
    "PhysicalPsfConfig",
    "PhysicalPsfField",
    "SiteConfig",
    "anisotropic_zenith_stretch",
    "build_atmosphere_layers",
    "bufton_wind",
    "cn2_from_seeing",
    "enu_sky_basis",
    "noll_zernikes",
    "powerlaw_lam_eff",
    "project_enu_to_sky",
    "r0_from_cn2",
    "render_physical_psf_grid",
    "sed_beta_from_gi",
    "zenith_direction_sky",
]

# Els et al. (2009) Maunakea 13N median free-atmosphere MASS profile.
DEFAULT_FREE_ALT_KM: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_FREE_CN2_M13: tuple[float, ...] = (
    5.11e-15,
    2.46e-15,
    8.98e-16,
    1.72e-14,
    6.21e-15,
    2.03e-14,
)
DEFAULT_GROUND_ALT_KM: tuple[float, ...] = (0.025, 0.200)
DEFAULT_GROUND_WEIGHTS: tuple[float, ...] = (0.6, 0.4)


def cn2_from_seeing(fwhm_500_arcsec: float) -> float:
    """Integrated $C_n^2\\,dh$ [$\\mathrm{m}^{1/3}$] for Kolmogorov FWHM [arcsec] at 500 nm."""
    if fwhm_500_arcsec <= 0.0:
        raise ValueError(f"fwhm_500_arcsec must be > 0, got {fwhm_500_arcsec}")
    r0 = 0.98 * 500e-9 / np.radians(float(fwhm_500_arcsec) / 3600.0)
    k = 2.0 * np.pi / 500e-9
    return float(r0 ** (-5.0 / 3.0) / (0.423 * k * k))


def r0_from_cn2(j_m13: float) -> float:
    """Fried parameter $r_0(500\\,\\mathrm{nm})$ [m] from integrated $C_n^2\\,dh$ [$\\mathrm{m}^{1/3}$]."""
    if j_m13 <= 0.0:
        raise ValueError(f"j_m13 must be > 0, got {j_m13}")
    k = 2.0 * np.pi / 500e-9
    return float((0.423 * k * k * float(j_m13)) ** (-3.0 / 5.0))


def bufton_wind(altitude_asl_km: float | np.ndarray) -> np.ndarray | float:
    """Bufton (1973) wind speed [m/s] as a function of altitude above sea level [km]."""
    h = np.asarray(altitude_asl_km, dtype=np.float64)
    speed = 5.0 + 30.0 * np.exp(-((h - 9.4) / 4.8) ** 2)
    return float(speed) if np.ndim(altitude_asl_km) == 0 else speed


def enu_sky_basis(
    alt_deg: float,
    az_deg: float,
    *,
    lat_deg: float = 19.8253,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(los, e_west, e_north)` unit vectors in local `(East, North, Up)` coordinates."""
    a = np.radians(float(alt_deg))
    az = np.radians(float(az_deg))
    phi = np.radians(float(lat_deg))
    los = np.array([np.cos(a) * np.sin(az), np.cos(a) * np.cos(az), np.sin(a)], dtype=np.float64)
    pole = np.array([0.0, np.cos(phi), np.sin(phi)], dtype=np.float64)
    e_north = pole - float(pole @ los) * los
    e_north /= np.linalg.norm(e_north)
    e_east = np.cross(e_north, los)
    return los, -e_east, e_north


def project_enu_to_sky(
    vec_enu: np.ndarray,
    alt_deg: float,
    az_deg: float,
    *,
    lat_deg: float = 19.8253,
) -> tuple[float, float]:
    """Project an `(East, North, Up)` vector onto the sky-tangent `(west, north)` basis."""
    _, e_west, e_north = enu_sky_basis(alt_deg, az_deg, lat_deg=lat_deg)
    v = np.asarray(vec_enu, dtype=np.float64)
    return float(v @ e_west), float(v @ e_north)


def zenith_direction_sky(
    alt_deg: float,
    az_deg: float,
    *,
    lat_deg: float = 19.8253,
) -> tuple[float, float]:
    """Unit `(west, north)` direction vector pointing toward local zenith on the sky plane."""
    zw, zn = project_enu_to_sky(np.array([0.0, 0.0, 1.0]), alt_deg, az_deg, lat_deg=lat_deg)
    norm = float(np.hypot(zw, zn))
    if norm == 0.0:
        return (0.0, 1.0)
    return (zw / norm, zn / norm)


def anisotropic_zenith_stretch(
    e1: float | np.ndarray,
    e2: float | np.ndarray,
    *,
    airmass: float,
    zenith_pa_rad: float,
    coeff_tan2z: float,
) -> tuple[np.ndarray | np.floating, np.ndarray | np.floating]:
    """Add zenith-aligned anisotropic PSF elongation scaling with $\\tan^2 z = X^2 - 1$.

    Parameters
    ----------
    e1, e2 : float or np.ndarray
        Baseline PSF ellipticity components in the sky frame.
    airmass : float
        Exposure airmass $X \\ge 1$.
    zenith_pa_rad : float
        Position angle [radians] of the zenith direction in the same frame as `(e1, e2)`.
    coeff_tan2z : float
        Amplitude $\\alpha$ such that $\\Delta e_{\\mathrm{zen}} = \\alpha \\tan^2 z$.

    Returns
    -------
    e1_out, e2_out : np.ndarray
        Stretched PSF ellipticity components.
    """
    tan2_z = max(float(airmass) ** 2 - 1.0, 0.0)
    de = float(coeff_tan2z) * tan2_z
    c2 = np.cos(2.0 * float(zenith_pa_rad))
    s2 = np.sin(2.0 * float(zenith_pa_rad))
    return (
        np.asarray(e1, dtype=np.float64) + de * c2,
        np.asarray(e2, dtype=np.float64) + de * s2,
    )


def sed_beta_from_gi(gi_color: float | np.ndarray) -> np.ndarray:
    """Power-law SED slope $\\beta$ ($f_\\lambda \\propto \\lambda^\\beta$) matching AB $g - i$.

    Uses $g = 475\\,\\mathrm{nm}$ and $i = 770\\,\\mathrm{nm}$:
    $g - i = 2.5(\\beta + 2)\\log_{10}(770 / 475)$, so redder objects have larger $\\beta$.
    """
    return -2.0 + np.asarray(gi_color, dtype=np.float64) / (2.5 * np.log10(770.0 / 475.0))


def powerlaw_lam_eff(
    beta: float,
    *,
    band_nm: tuple[float, float] = (566.0, 714.0),
    lam0_nm: float = 640.0,
) -> float:
    """Photon-weighted effective wavelength [nm] of $f_\\lambda \\propto \\lambda^\\beta$ in a top-hat band."""
    w = np.linspace(float(band_nm[0]), float(band_nm[1]), 200)
    photons = (w / float(lam0_nm)) ** float(beta) * w
    return float(np.sum(w * photons) / np.sum(photons))


@dataclass(frozen=True)
class SiteConfig:
    """Observing site, telescope aperture, and bandpass geometry (defaults: CFHT MegaPrime r)."""

    lat_deg: float = 19.8253
    elevation_km: float = 4.2
    diam_m: float = 3.58
    obscuration: float = 0.38
    n_struts: int = 4
    strut_width_m: float = 0.05
    pixel_scale_arcsec: float = 0.187
    band_nm: tuple[float, float] = (566.0, 714.0)
    lam0_nm: float = 640.0
    fov_deg: float = 1.3
    charge_diffusion_arcsec: float = 0.04


@dataclass(frozen=True)
class AtmosphereConfig:
    """Per-exposure atmospheric state for frozen-flow von Kármán phase screens.

    The phase screens hold turbulence below `kcrit / r0_500` cycles per metre and GalSim's second
    kick adds the rest. A screen of pixel `screen_scale_m` resolves turbulence well only up to about
    40% of its Nyquist frequency `1 / (2 screen_scale_m)`; turbulence between there and the split
    is lost and the PSF comes out too small. `kcrit=None` sets the split to `1 / 2.5` of the
    Nyquist frequency, `kcrit = r0_500 / (5 screen_scale_m)`, so any screen pixel gives the size of
    GalSim's analytic von Kármán PSF and `screen_scale_m` trades only memory against how much
    turbulence varies across the field.
    """

    airmass: float = 1.1
    alt_deg: float = 65.0
    az_deg: float = 180.0
    exptime_s: float = 300.0
    dimm_seeing_arcsec: float = 0.65
    mass_seeing_arcsec: float = 0.35
    wind_speed_mps: float = 6.0
    wind_dir_deg: float = 90.0
    pressure_kpa: float = 61.7
    temp_k: float = 275.0
    outer_scale_m: float = 25.5
    dome_speed_mps: float = 1.0
    free_alt_km: tuple[float, ...] = DEFAULT_FREE_ALT_KM
    free_cn2_m13: tuple[float, ...] = DEFAULT_FREE_CN2_M13
    ground_alt_km: tuple[float, ...] = DEFAULT_GROUND_ALT_KM
    ground_weights: tuple[float, ...] = DEFAULT_GROUND_WEIGHTS
    atm_scale: float = 1.0
    gl_scale: float = 1.0
    screen_scale_m: float = 0.5
    kcrit: float | None = None
    include_free: bool = True
    include_ground: bool = True
    include_dome: bool = True


@dataclass(frozen=True)
class OpticsConfig:
    """Field-dependent Noll Zernike aberration model (waves at `lam0_nm`)."""

    field_radius_arcsec: float = 0.6 * 3600.0
    defocus_curv: float = 0.10
    astig_const: tuple[float, float] = (0.04, 0.04)
    astig_field: float = 0.25
    astig_rot: float = 0.0
    coma_field: float = 0.12
    night_state: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ccd_defocus: Mapping[int, float] = field(default_factory=dict)
    ccd_extra_T: Mapping[int, float] = field(default_factory=dict)


def noll_zernikes(
    u_arcsec: float,
    v_arcsec: float,
    *,
    optics: OpticsConfig,
    ccd_id: int | None = None,
) -> np.ndarray:
    """Evaluate Noll Zernike coefficients `z[0..11]` [waves] at focal-plane `(u, v)` [arcsec]."""
    x = float(u_arcsec) / float(optics.field_radius_arcsec)
    y = float(v_arcsec) / float(optics.field_radius_arcsec)
    piston, tx, ty = optics.night_state
    z = np.zeros(12, dtype=np.float64)
    ccd_dz = float(optics.ccd_defocus.get(ccd_id, 0.0)) if ccd_id is not None else 0.0
    z[4] = piston + tx * x + ty * y + optics.defocus_curv * (x * x + y * y) + ccd_dz
    a5, a6 = optics.astig_const
    af, ar = optics.astig_field, optics.astig_rot
    z[5] = a5 + af * 2.0 * x * y + ar * (x * x - y * y)
    z[6] = a6 + af * (x * x - y * y) - ar * 2.0 * x * y
    z[7] = optics.coma_field * y
    z[8] = optics.coma_field * x
    return z


@dataclass(frozen=True)
class AtmosphereLayer:
    """Single frozen-flow turbulent layer scaled along the line of sight."""

    altitude_los_km: float
    cn2_eff_m13: float
    vx_west_mps: float
    vy_north_mps: float
    screen_size_m: float


def build_atmosphere_layers(
    atm: AtmosphereConfig,
    rng: np.random.Generator,
    *,
    site: SiteConfig = SiteConfig(),
    j_dome: float = 0.0,
) -> list[AtmosphereLayer]:
    """Construct line-of-sight atmospheric layers from site seeing and wind telemetry."""
    airmass = float(atm.airmass)
    free_j = np.asarray(atm.free_cn2_m13, dtype=np.float64)
    if np.isfinite(atm.mass_seeing_arcsec) and atm.mass_seeing_arcsec > 0.0:
        free_j = free_j * (cn2_from_seeing(atm.mass_seeing_arcsec) / float(free_j.sum()))
    if np.isfinite(atm.dimm_seeing_arcsec) and atm.dimm_seeing_arcsec > 0.0:
        j_dimm = cn2_from_seeing(atm.dimm_seeing_arcsec)
    else:
        j_dimm = float(free_j.sum()) + 2.41e-13

    j_ground = max(j_dimm - float(free_j.sum()), 0.1 * j_dimm) * float(atm.gl_scale)
    free_j = free_j * float(atm.atm_scale)
    j_ground = j_ground * float(atm.atm_scale)

    toward = np.radians(float(atm.wind_dir_deg) + 180.0)
    v_ground = float(atm.wind_speed_mps) * np.array(
        [np.sin(toward), np.cos(toward), 0.0], dtype=np.float64
    )

    raw_layers: list[tuple[float, float, float, float]] = []
    if atm.include_ground:
        vw, vn = project_enu_to_sky(v_ground, atm.alt_deg, atm.az_deg, lat_deg=site.lat_deg)
        for h_km, weight in zip(atm.ground_alt_km, atm.ground_weights):
            raw_layers.append((float(h_km), float(weight) * j_ground, vw, vn))

    if atm.include_free:
        for h_km, j_layer in zip(atm.free_alt_km, free_j):
            speed = float(bufton_wind(site.elevation_km + float(h_km)))
            direction = toward if h_km < 3.0 else np.radians(90.0 + float(rng.normal(0.0, 30.0)))
            v_vec = speed * np.array([np.sin(direction), np.cos(direction), 0.0], dtype=np.float64)
            vw, vn = project_enu_to_sky(v_vec, atm.alt_deg, atm.az_deg, lat_deg=site.lat_deg)
            raw_layers.append((float(h_km), float(j_layer), vw, vn))

    if atm.include_dome and j_dome > 0.0:
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        raw_layers.append(
            (0.0, float(j_dome), atm.dome_speed_mps * np.cos(angle), atm.dome_speed_mps * np.sin(angle))
        )

    layers: list[AtmosphereLayer] = []
    for h_km, j_val, vw, vn in raw_layers:
        fov_m = h_km * airmass * 1000.0 * np.radians(site.fov_deg)
        size_m = site.diam_m + fov_m + float(np.hypot(vw, vn)) * atm.exptime_s + 20.0
        size_m = float(min(4096.0, 64.0 * np.ceil(size_m / 64.0)))
        layers.append(
            AtmosphereLayer(
                altitude_los_km=h_km * airmass,
                cn2_eff_m13=j_val * airmass,
                vx_west_mps=vw,
                vy_north_mps=vn,
                screen_size_m=size_m,
            )
        )
    return layers


@dataclass(frozen=True)
class PhysicalPsfConfig:
    """Configuration for a `PhysicalPsfField` (`psf_true`) exposure."""

    ra0_deg: float
    dec0_deg: float
    site: SiteConfig = field(default_factory=SiteConfig)
    atmosphere: AtmosphereConfig = field(default_factory=AtmosphereConfig)
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    j_dome: float = 0.0
    exposure_ellipticity: tuple[float, float] = (0.0, 0.0)
    n_photons: int = 200_000
    stamp_size: int = 33
    seed: int = 0
    include_optics: bool = True
    include_dcr: bool = True
    include_diffusion: bool = True
    default_gi_color: float = 0.8


class PhysicalPsfField:
    """Physical ground-based `psf_true` simulator conforming to `narcissus.contracts.PsfField`.

    Evaluates a unit-sum postage stamp at any `(ra, dec)` and optional source color `g - i`
    using GalSim atmospheric phase screens, Zernike optics, chromatic DCR, and charge diffusion.
    """

    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def __init__(self, config: PhysicalPsfConfig) -> None:
        self.config = config
        self._layers = build_atmosphere_layers(
            config.atmosphere,
            np.random.default_rng(config.seed),
            site=config.site,
            j_dome=config.j_dome,
        )
        self._screens: list[Any] | None = None
        self._aper: Any | None = None
        self._r0_500: float | None = None
        self._kmax: float | None = None
        self._bandpass: Any | None = None
        self._dcr_op: Any | None = None
        self._second_kicks: dict[tuple[int, float, float], Any] = {}

    @property
    def layers(self) -> list[AtmosphereLayer]:
        """Line-of-sight atmospheric layers built for this exposure."""
        return list(self._layers)

    def _ensure_galsim_state(self) -> None:
        if self._screens is not None:
            return
        import galsim

        cfg = self.config
        site = cfg.site
        atm = cfg.atmosphere
        j_total = sum(layer.cn2_eff_m13 for layer in self._layers)
        self._r0_500 = r0_from_cn2(j_total)
        r0_lam0 = self._r0_500 * (site.lam0_nm / 500.0) ** 1.2
        kcrit = atm.kcrit if atm.kcrit is not None else self._r0_500 / (5.0 * atm.screen_scale_m)
        self._kmax = kcrit / r0_lam0

        # GalSim draws a random seed when given 0, so the layers' seeds are at least 1.
        seeds = 1 + np.random.SeedSequence(cfg.seed).generate_state(len(self._layers)) % (2**31 - 1)
        self._screens = [
            galsim.AtmosphericScreen(
                screen_size=layer.screen_size_m,
                screen_scale=atm.screen_scale_m,
                altitude=layer.altitude_los_km,
                r0_500=r0_from_cn2(layer.cn2_eff_m13),
                L0=atm.outer_scale_m,
                vx=layer.vx_west_mps,
                vy=layer.vy_north_mps,
                rng=galsim.BaseDeviate(int(seed)),
            )
            for layer, seed in zip(self._layers, seeds)
        ]
        self._aper = galsim.Aperture(
            diam=site.diam_m,
            obscuration=site.obscuration,
            nstruts=site.n_struts,
            strut_thick=site.strut_width_m / site.diam_m,
            lam=site.lam0_nm,
            oversampling=0.5,
            pad_factor=0.5,
        )
        b0, b1 = site.band_nm
        self._bandpass = galsim.Bandpass(
            galsim.LookupTable([b0 - 1.0, b0, b1, b1 + 1.0], [0.0, 1.0, 1.0, 0.0], interpolant="linear"),
            "nm",
        )
        zdir = zenith_direction_sky(atm.alt_deg, atm.az_deg, lat_deg=site.lat_deg)
        self._dcr_op = _make_dcr_photon_op(
            zenith_deg=90.0 - atm.alt_deg,
            zdir=zdir,
            pressure_kpa=atm.pressure_kpa,
            temp_k=atm.temp_k,
            lam0_nm=site.lam0_nm,
            pixel_scale=site.pixel_scale_arcsec,
        )

    def _get_second_kick(self, lam_nm: float) -> Any:
        import galsim

        assert self._r0_500 is not None and self._kmax is not None
        site = self.config.site
        lam_bin = int(round(lam_nm / 5.0) * 5)
        key = (lam_bin, round(self._r0_500, 5), round(self._kmax, 5))
        if key not in self._second_kicks:
            r0 = self._r0_500 * (lam_bin / 500.0) ** 1.2
            self._second_kicks[key] = galsim.SecondKick(
                lam=float(lam_bin),
                r0=r0,
                diam=site.diam_m,
                obscuration=site.obscuration,
                kcrit=self._kmax * r0,
            )
        return self._second_kicks[key]

    def _gnomonic_uv_arcsec(self, ra_deg: float, dec_deg: float) -> tuple[float, float]:
        ra, dec = np.radians(ra_deg), np.radians(dec_deg)
        ra0, dec0 = np.radians(self.config.ra0_deg), np.radians(self.config.dec0_deg)
        cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
        u_west = -np.degrees(np.cos(dec) * np.sin(ra - ra0) / cos_c) * 3600.0
        v_north = (
            np.degrees((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_c)
            * 3600.0
        )
        return float(u_west), float(v_north)

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp:
        """Draw a unit-sum physical PSF stamp at `(ra, dec)` with optional source color."""
        import galsim

        del sed_id, flux
        self._ensure_galsim_state()
        assert self._screens is not None and self._r0_500 is not None and self._kmax is not None

        cfg = self.config
        site = cfg.site
        u_arcsec, v_arcsec = self._gnomonic_uv_arcsec(float(ra), float(dec))

        if isinstance(color, Mapping):
            gi = float(next(iter(color.values()))) if color else cfg.default_gi_color
        elif color is not None:
            gi = float(color)
        else:
            gi = cfg.default_gi_color
        beta = float(sed_beta_from_gi(gi))

        screens = list(self._screens)
        if cfg.include_optics:
            zern = noll_zernikes(u_arcsec, v_arcsec, optics=cfg.optics, ccd_id=ccd_id)
            screens.append(
                galsim.OpticalScreen(
                    diam=site.diam_m,
                    aberrations=zern.tolist(),
                    obscuration=site.obscuration,
                    lam_0=site.lam0_nm,
                )
            )
        psl = galsim.PhaseScreenList(screens)
        lam = powerlaw_lam_eff(beta, band_nm=site.band_nm, lam0_nm=site.lam0_nm)
        sk = self._get_second_kick(lam)
        r0_lam0 = self._r0_500 * (site.lam0_nm / 500.0) ** 1.2
        psf = galsim.PhaseScreenPSF(
            psl,
            lam=site.lam0_nm,
            aper=self._aper,
            exptime=cfg.atmosphere.exptime_s,
            theta=(u_arcsec * galsim.arcsec, v_arcsec * galsim.arcsec),
            second_kick=sk,
            kcrit=self._kmax * r0_lam0,
        )

        sig2 = (site.charge_diffusion_arcsec ** 2 if cfg.include_diffusion else 0.0) + (
            0.5 * float(cfg.optics.ccd_extra_T.get(ccd_id, 0.0)) if cfg.include_optics else 0.0
        )
        obj = galsim.Convolve(psf, galsim.Gaussian(sigma=np.sqrt(sig2))) if sig2 > 0.0 else psf
        obj = obj.shear(g1=cfg.exposure_ellipticity[0], g2=cfg.exposure_ellipticity[1])

        ops: list[Any] = []
        if cfg.include_dcr:
            b0, b1 = site.band_nm
            wave = np.linspace(b0 - 1.0, b1 + 1.0, 200)
            sed = galsim.SED(
                galsim.LookupTable(wave, (wave / site.lam0_nm) ** beta), "nm", "flambda"
            )
            ops = [galsim.WavelengthSampler(sed, self._bandpass), self._dcr_op]

        # Deterministic per-position seed for common-random-number reproducibility.
        key = (cfg.seed, int(exp_id), int(ccd_id), band, round(float(ra), 7), round(float(dec), 7))
        pos_seed = zlib.crc32(repr(key).encode()) % (2**31 - 1) + 1
        rng = galsim.BaseDeviate(pos_seed)
        offset = (0.0, 0.0)
        if render_mode is RenderMode.POSITION:
            ud = galsim.UniformDeviate(rng)
            offset = (float(ud() - 0.5), float(ud() - 0.5))

        im = obj.drawImage(
            nx=cfg.stamp_size,
            ny=cfg.stamp_size,
            scale=site.pixel_scale_arcsec,
            method="phot",
            n_photons=cfg.n_photons,
            rng=rng,
            offset=offset,
            photon_ops=ops,
        )
        arr = np.asarray(im.array, dtype=np.float64)
        total = float(arr.sum())
        if total > 0.0:
            arr = arr / total
        return PsfStamp(
            image=arr,
            pixel_scale=site.pixel_scale_arcsec,
            includes_pixel=True,
            stamp_origin=StampOrigin.TRUE_CENTER,
            interpolant=self.interpolant,
            offset=offset,
        )


def _make_dcr_photon_op(
    *,
    zenith_deg: float,
    zdir: tuple[float, float],
    pressure_kpa: float,
    temp_k: float,
    lam0_nm: float,
    pixel_scale: float,
) -> Any:
    """Create a GalSim `PhotonOp` shifting each photon toward zenith by `R(lambda) - R(lam0)`."""
    import galsim

    class _DcrPhotonOp(galsim.PhotonOp):
        def __init__(self) -> None:
            self.z = zenith_deg * galsim.degrees
            self.zdir = zdir
            self.p = pressure_kpa
            self.t = temp_k
            self.r0 = galsim.dcr.get_refraction(
                lam0_nm, self.z, pressure=self.p, temperature=self.t, H2O_pressure=0.1
            )

        def applyTo(self, photon_array: Any, local_wcs: Any = None, rng: Any = None) -> None:
            del local_wcs, rng
            ref = (
                galsim.dcr.get_refraction(
                    photon_array.wavelength,
                    self.z,
                    pressure=self.p,
                    temperature=self.t,
                    H2O_pressure=0.1,
                )
                - self.r0
            )
            shift_px = np.degrees(ref) * 3600.0 / pixel_scale
            photon_array.x += shift_px * self.zdir[0]
            photon_array.y += shift_px * self.zdir[1]

    return _DcrPhotonOp()


class GriddedPsfField:
    """Pixel-frame `PsfField` backed by pre-rendered unit-sum stamp grids on each `(exp_id, ccd_id)`.

    ``grids[(exp_id, ccd_id)]`` has shape ``(ny_grid, nx_grid, stamp, stamp)`` over regular 1-based
    pixel nodes spanning ``[1, ccd_nx] × [1, ccd_ny]``. :meth:`eval_at_pixels` interpolates
    bilinearly between grid nodes and renormalises each stamp to unit sum, so :func:`images.inject`
    streams a physical PSF at PSFEx speed without re-shooting photons per object.
    """

    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def __init__(
        self,
        grids: Mapping[tuple[int, int], np.ndarray],
        *,
        ccd_nx: int = 2048,
        ccd_ny: int = 4612,
        pixel_scale: float = 0.1857,
        interpolant: str = "lanczos15",
    ) -> None:
        self.grids = {(int(e), int(c)): np.asarray(g, dtype=np.float64) for (e, c), g in grids.items()}
        self.ccd_nx = int(ccd_nx)
        self.ccd_ny = int(ccd_ny)
        self.pixel_scale = float(pixel_scale)
        self.interpolant = str(interpolant)

    def eval_at_pixels(
        self,
        x_1based: np.ndarray,
        y_1based: np.ndarray,
        *,
        exp_id: int,
        ccd_id: int,
    ) -> np.ndarray:
        """Return `(N, stamp, stamp)` unit-sum pixel-frame PSF stamps at 1-based pixel coordinates."""
        g = self.grids[(int(exp_id), int(ccd_id))]
        ny_g, nx_g, _, _ = g.shape
        x = np.asarray(x_1based, dtype=np.float64)
        y = np.asarray(y_1based, dtype=np.float64)
        gx = np.clip((x - 1.0) / max(self.ccd_nx - 1, 1) * (nx_g - 1), 0.0, nx_g - 1.0)
        gy = np.clip((y - 1.0) / max(self.ccd_ny - 1, 1) * (ny_g - 1), 0.0, ny_g - 1.0)
        ix0 = np.floor(gx).astype(np.int64)
        iy0 = np.floor(gy).astype(np.int64)
        ix1 = np.minimum(ix0 + 1, nx_g - 1)
        iy1 = np.minimum(iy0 + 1, ny_g - 1)
        fx = (gx - ix0)[:, None, None]
        fy = (gy - iy0)[:, None, None]
        out = (
            (1.0 - fy) * (1.0 - fx) * g[iy0, ix0]
            + (1.0 - fy) * fx * g[iy0, ix1]
            + fy * (1.0 - fx) * g[iy1, ix0]
            + fy * fx * g[iy1, ix1]
        )
        sums = out.sum(axis=(1, 2), keepdims=True)
        return out / np.where(sums > 0.0, sums, 1.0)

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp:
        """Return the CCD-centre stamp when called without pixel coordinates."""
        del ra, dec, band, sed_id, flux, color, render_mode
        st = self.eval_at_pixels(
            np.array([0.5 * (self.ccd_nx + 1.0)]),
            np.array([0.5 * (self.ccd_ny + 1.0)]),
            exp_id=exp_id,
            ccd_id=ccd_id,
        )[0]
        return PsfStamp(
            image=st,
            pixel_scale=self.pixel_scale,
            includes_pixel=True,
            stamp_origin=StampOrigin.TRUE_CENTER,
            interpolant=self.interpolant,
        )


def render_physical_psf_grid(
    psf_field: PhysicalPsfField,
    ccd_headers: Mapping[int, Any],
    *,
    exp_id: int,
    band: str = "cfis_megacam_r",
    nx_grid: int = 5,
    ny_grid: int = 9,
    ccd_nx: int = 2048,
    ccd_ny: int = 4612,
    color: float | None = None,
) -> dict[int, np.ndarray]:
    """Pre-render a `PhysicalPsfField` onto `(ny_grid, nx_grid, stamp, stamp)` pixel-frame grids.

    Each sky-frame stamp from `psf_field.eval` (drawn on `(+west, +north)` axes) is flipped to
    GalSim's `(+east, +north)` tangent plane and mapped into the CCD's pixel frame via its local
    WCS (`lw.toImage`), so :class:`GriddedPsfField` preserves exact sky-frame orientation across
    rotated or flipped CCDs.
    """
    import galsim

    s = int(psf_field.config.stamp_size)
    scale = float(psf_field.config.site.pixel_scale_arcsec)
    xg = np.linspace(1.0, float(ccd_nx), int(nx_grid))
    yg = np.linspace(1.0, float(ccd_ny), int(ny_grid))
    interp = galsim.Lanczos(15)
    out: dict[int, np.ndarray] = {}
    for ccd_id, hdr in ccd_headers.items():
        gs_wcs = galsim.AstropyWCS(header=hdr)
        grid = np.empty((int(ny_grid), int(nx_grid), s, s), dtype=np.float32)
        for iy, y1 in enumerate(yg):
            for ix, x1 in enumerate(xg):
                pos = galsim.PositionD(float(x1), float(y1))
                sky = gs_wcs.toWorld(pos)
                st = psf_field.eval(
                    sky.ra / galsim.degrees,
                    sky.dec / galsim.degrees,
                    exp_id=int(exp_id),
                    ccd_id=int(ccd_id),
                    band=band,
                    color=color,
                    render_mode=RenderMode.CENTRED,
                )
                # PhysicalPsfField draws (+west, +north); flip x to GalSim's (+east, +north) before toImage.
                arr_en = np.ascontiguousarray(st.image[:, ::-1], dtype=np.float64)
                sky_obj = galsim.InterpolatedImage(
                    galsim.Image(arr_en, scale=scale),
                    normalization="flux",
                    x_interpolant=interp,
                )
                pix_obj = gs_wcs.local(pos).toImage(sky_obj)
                pix_im = pix_obj.drawImage(nx=s, ny=s, scale=1.0, method="no_pixel").array
                tot = float(pix_im.sum())
                grid[iy, ix] = (pix_im / tot if tot > 0.0 else pix_im).astype(np.float32)
        out[int(ccd_id)] = grid
    return out
