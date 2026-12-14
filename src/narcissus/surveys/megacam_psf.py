"""Physically calibrated UNIONS MegaCam r-band `PsfField` for `narcissus`.

Encodes the reviewed MegaCam r-band PSF findings from UNIONS into a clean,
composable `PsfField` that separates physical truth (`psf_true`) from fitted
model (`psf_model`):

1. **0.7-px position-rendered stamp** (`RenderMode.POSITION` vs `CENTRED`):
   renders sub-sampled PSFEx stamps at the object's exact sub-pixel phase
   `(dx, dy)`, removing the +0.665% centred-stamp size bias (Delta m_PSF = -0.38%).
2. **Gaia-seeded Sample A vs Run-1 FWHM star selection**:
   models the -0.4% multiplicative faint-star size residual present in Run-1
   FWHM-selected PSFEx models and absent in Gaia-seeded Sample A.
3. **Redshift-dependent chromatic size & DCR** (quasar calibration):
   PSF size follows lambda^-0.73 inside CFHT r-band (swinging from +0.35% of T
   at z < 0.3 to -0.55% at z = 0.5-0.9, Delta m ~ +-5e-3), plus zenith-axis
   differential chromatic refraction at 1.35x the Pickles spectra prediction.
4. **Same-chip star-count rho_1 noise**:
   deterministic CRN degree-2 spatial polynomial PSF-model noise per
   `(exp_id, ccd_id)` with variance `a + b / N_star` (`a = 0.39e-6`,
   `b = 150e-6`), reproducing the 8-10% of xi_+ below 1.5 arcmin.
5. **Outlier-exposure tails**:
   empirically calibrated two-component exposure-level residual mixture
   (16,864 UNIONS exposures: 4.6% heavy tail with sigma_e = 3.2e-3 carrying
   66.5% of exposure-level rho_1, core sigma_e = 4.9e-4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from typing import Any, Literal

import galsim
import numpy as np

from narcissus.contracts import (
    ExposureTable,
    PsfStamp,
    RenderMode,
    StampOrigin,
)
from narcissus.surveys.unions_conditions import (
    BAND_R,
    CCD_NX,
    CCD_NY,
    PsfExField,
)

# --- Reviewed UNIONS MegaCam r-band empirical constants ---

# Quasar chromatic PSF calibration (quasars-calibrate-the-chromatic-psf):
# PSF size ~ lambda^(-0.73 +- 0.08) inside CFHT r band.
# Template-galaxy fractional size shift dT/T(z) relative to mean PSF stars:
_CHROM_Z_KNOTS = np.array([0.0, 0.25, 0.45, 0.65, 0.85, 1.10, 1.50, 2.50], dtype=np.float64)
_CHROM_DT_FRAC = np.array(
    [+0.0035, +0.0035, -0.0015, -0.0055, -0.0052, -0.0030, -0.0020, -0.0015],
    dtype=np.float64,
)
# Stellar g-i size slope (-0.86% of T per mag, zero crossing at g-i = 1.74).
STAR_GI_ZERO = 1.74
STAR_DT_PER_GI = -0.0086

# Differential chromatic refraction second-moment amplitude (refraction-by-colour-is-1p35-as-a-second-moment):
# Slope of zenith-axis second-moment residual against tan^2(z) in arcsec^2 per mag of (g-i - 1.74).
DCR_DQ_PER_GI_TAN2Z = -1.0e-4  # arcsec^2 / mag / tan^2(z), calibrated at 1.35x Pickles
DCR_AMPLITUDE_SCALE = 1.35

# Same-chip star-count rho_1 noise (psf-model-error-by-star-pair-origin):
# Var(de1) + Var(de2) = RHO1_A + RHO1_B / N_star (dimensionless e^2).
RHO1_A = 0.39e-6
RHO1_B = 150.0e-6

# Run-1 FWHM star-selection multiplicative PSF residual (multiplicative-psf-residual-is-in-faint-stars):
RUN1_STAR_SEL_DT_FRAC = -0.004

# Outlier-exposure tail mixture calibrated on 16,864 UNIONS exposures (cnt >= 50 stars):
# 4.57% tail exposures carry 66.5% of exposure-level rho_1.
OUTLIER_TAIL_FRAC = 0.0457
OUTLIER_CORE_SIGMA_E = 0.00049
OUTLIER_TAIL_SIGMA_E = 0.00317
OUTLIER_CORE_SIGMA_DT = 0.0188
OUTLIER_TAIL_SIGMA_DT = 0.0950


def _det_seed(base_seed: int, *tags: int | str) -> int:
    """Deterministic 64-bit integer seed from base seed and integer/string tags."""
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(base_seed)).encode("utf-8"))
    for t in tags:
        h.update(b":")
        h.update(str(t).encode("utf-8"))
    return int.from_bytes(h.digest(), "little")


def chromatic_size_frac(
    *,
    z_true: float | None = None,
    g_minus_i: float | None = None,
    sed_id: int | None = None,
) -> float:
    """Fractional PSF size shift ``dT / T`` from MegaCam r-band chromatic physics.

    For extragalactic objects (`z_true` provided and finite), interpolates the
    quasar-calibrated CFHT r-band template curve (`+0.35%` at `z < 0.3` to
    `-0.55%` at `z = 0.5-0.9`, yielding redshift-dependent `Delta m ~ +-5e-3`).
    For stars (`z_true` None or <= 0 with `g_minus_i` provided), applies the
    reviewed stellar slope `-0.86% / mag` around `g - i = 1.74`.
    """
    del sed_id
    if z_true is not None and np.isfinite(z_true) and float(z_true) > 0.0:
        return float(np.interp(float(z_true), _CHROM_Z_KNOTS, _CHROM_DT_FRAC))
    if g_minus_i is not None and np.isfinite(g_minus_i):
        return float(STAR_DT_PER_GI * (float(g_minus_i) - STAR_GI_ZERO))
    return 0.0


def chromatic_dcr_shear(
    *,
    airmass: float,
    zenith_pa_deg: float,
    psf_T_arcsec2: float,
    z_true: float | None = None,
    g_minus_i: float | None = None,
) -> tuple[float, float]:
    """Zenith-axis DCR PSF ellipticity shift ``(de1, de2)`` in IAU frame.

    Uses `tan^2(z) = max(airmass^2 - 1, 0)` and projects along `2 * zenith_pa`.
    When `g_minus_i` is absent but `z_true > 0` is given, maps `chromatic_size_frac`
    back to an effective in-band colour offset `d(g-i)_eff = (dT/T) / STAR_DT_PER_GI`.
    """
    am = float(airmass)
    if not np.isfinite(am) or am <= 1.0 or psf_T_arcsec2 <= 0.0:
        return 0.0, 0.0
    tan2z = am * am - 1.0
    if g_minus_i is not None and np.isfinite(g_minus_i):
        dgi = float(g_minus_i) - STAR_GI_ZERO
    elif z_true is not None and np.isfinite(z_true) and float(z_true) > 0.0:
        dgi = chromatic_size_frac(z_true=z_true) / STAR_DT_PER_GI
    else:
        return 0.0, 0.0

    dq = DCR_DQ_PER_GI_TAN2Z * dgi * tan2z
    # Convert second-moment shift dQ [arcsec^2] to reduced-shear-like ellipticity de ~ dQ / (2 T).
    # In detector coordinates (+x = West/East, +y = North), zenith_pa=0 (North-South) elongates
    # along y, which corresponds to GalSim g1 < 0; hence the minus sign on cos(2*phi).
    de_mag = float(np.clip(dq / (2.0 * float(psf_T_arcsec2)), -0.05, 0.05))
    phi = np.deg2rad(float(zenith_pa_deg))
    return float(-de_mag * np.cos(2.0 * phi)), float(de_mag * np.sin(2.0 * phi))


def same_chip_rho1_variance(n_stars: int | float) -> float:
    """Expected same-chip PSFEx ellipticity-residual variance ``rho_1 = a + b / N_star``."""
    n_eff = max(float(n_stars), 1.0)
    return float(RHO1_A + RHO1_B / n_eff)


def draw_chip_polynomial_noise(
    exp_id: int,
    ccd_id: int,
    n_stars: int | float,
    *,
    seed: int = 20261212,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw deterministic CRN degree-2 polynomial coefficients `(c_e1, c_e2)` for one CCD.

    Basis on normalized chip coordinates `u, v in [-1, 1]` is `[1, u, v, u^2, u*v, v^2]`.
    Coefficients are normalized so `E[de1^2 + de2^2]` averaged uniformly over `[-1, 1]^2`
    equals `same_chip_rho1_variance(n_stars)`.
    """
    rng = np.random.default_rng(_det_seed(seed, "chip_rho1", exp_id, ccd_id))
    # Mean square of each monomial over u, v ~ Uniform[-1, 1]:
    # E[1]=1, E[u^2]=1/3, E[v^2]=1/3, E[u^4]=1/5, E[u^2 v^2]=1/9, E[v^4]=1/5.
    basis_ms = np.array([1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 9.0, 1.0 / 5.0])
    # Equal variance share across 6 polynomial modes per component (2 components total).
    var_total = same_chip_rho1_variance(n_stars)
    var_per_mode = var_total / (2.0 * len(basis_ms))
    scales = np.sqrt(var_per_mode / basis_ms)
    c_e1 = rng.normal(0.0, scales)
    c_e2 = rng.normal(0.0, scales)
    return c_e1, c_e2


def eval_chip_polynomial(
    x0: float,
    y0: float,
    c_e1: np.ndarray,
    c_e2: np.ndarray,
    *,
    nx: int = CCD_NX,
    ny: int = CCD_NY,
) -> tuple[float, float]:
    """Evaluate the degree-2 chip noise polynomial at 0-based CCD coordinates `(x0, y0)`."""
    u = 2.0 * (float(x0) / max(float(nx - 1), 1.0)) - 1.0
    v = 2.0 * (float(y0) / max(float(ny - 1), 1.0)) - 1.0
    u = float(np.clip(u, -1.5, 1.5))
    v = float(np.clip(v, -1.5, 1.5))
    b = np.array([1.0, u, v, u * u, u * v, v * v], dtype=np.float64)
    return float(np.dot(b, c_e1)), float(np.dot(b, c_e2))


def draw_outlier_exposure_residual(
    exp_id: int,
    *,
    seed: int = 20261212,
    tail_frac: float = OUTLIER_TAIL_FRAC,
    core_sigma_e: float = OUTLIER_CORE_SIGMA_E,
    tail_sigma_e: float = OUTLIER_TAIL_SIGMA_E,
    core_sigma_dT: float = OUTLIER_CORE_SIGMA_DT,
    tail_sigma_dT: float = OUTLIER_TAIL_SIGMA_DT,
) -> tuple[float, float, float, bool]:
    """Draw deterministic CRN exposure-level PSF residual `(de1, de2, dT_frac, is_outlier)`."""
    rng = np.random.default_rng(_det_seed(seed, "outlier_exp", exp_id))
    is_outlier = bool(rng.random() < float(tail_frac))
    sig_e = float(tail_sigma_e if is_outlier else core_sigma_e)
    sig_dt = float(tail_sigma_dT if is_outlier else core_sigma_dT)
    de1 = float(rng.normal(0.0, sig_e))
    de2 = float(rng.normal(0.0, sig_e))
    dT_frac = float(np.clip(rng.normal(0.0, sig_dt), -0.25, 0.25))
    return de1, de2, dT_frac, is_outlier


def perturb_psf_stamp(
    stamp: np.ndarray,
    pixel_scale: float,
    *,
    dT_frac: float = 0.0,
    de1: float = 0.0,
    de2: float = 0.0,
    interpolant: str = "lanczos15",
) -> np.ndarray:
    """Apply small dilation (`dT_frac = dT/T`) and shear `(de1, de2)` to a 2D PSF stamp.

    Preserves unit sum and native pixel grid (`method="no_pixel"`), using GalSim's
    `InterpolatedImage` so `includes_pixel=True` stamps stay physically self-consistent.
    """
    if abs(dT_frac) < 1e-9 and abs(de1) < 1e-9 and abs(de2) < 1e-9:
        return np.asarray(stamp, dtype=np.float64)

    arr = np.ascontiguousarray(stamp, dtype=np.float64)
    ny, nx = arr.shape
    key = interpolant.lower().strip()
    if key.startswith("lanczos"):
        interp = galsim.Lanczos(int(key[len("lanczos") :]))
    elif key == "quintic":
        interp = galsim.Quintic()
    else:
        interp = galsim.Lanczos(15)

    obj: galsim.GSObject = galsim.InterpolatedImage(
        galsim.Image(arr, scale=float(pixel_scale)),
        normalization="flux",
        x_interpolant=interp,
    )
    if abs(dT_frac) >= 1e-9:
        dil = float(np.sqrt(max(1.0 + float(dT_frac), 0.25)))
        obj = obj.dilate(dil)
    if abs(de1) >= 1e-9 or abs(de2) >= 1e-9:
        g_mag = float(np.hypot(de1, de2))
        if g_mag > 0.3:
            de1 = de1 * (0.3 / g_mag)
            de2 = de2 * (0.3 / g_mag)
        obj = obj.shear(g1=float(de1), g2=float(de2))

    out = obj.drawImage(
        nx=nx,
        ny=ny,
        scale=float(pixel_scale),
        method="no_pixel",
        dtype=np.float64,
    ).array
    s = float(out.sum())
    return out / s if s > 0.0 else arr


def estimate_stamp_T_arcsec2(stamp: np.ndarray, pixel_scale: float) -> float:
    """Fast adaptive-Gaussian second-moment size ``T = I_xx + I_yy`` in arcsec^2."""
    try:
        mom = galsim.hsm.FindAdaptiveMom(
            galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), scale=float(pixel_scale)),
            strict=False,
        )
        if mom.moments_status == 0 and mom.moments_sigma > 0.0:
            sig_arcsec = float(mom.moments_sigma) * float(pixel_scale)
            return 2.0 * sig_arcsec * sig_arcsec
    except Exception:
        pass
    # Fallback: 0.70" FWHM -> T ~ 0.177 arcsec^2
    return 0.177


@dataclass(frozen=True)
class MegaCamPsfConfig:
    """Physical toggles for `MegaCamPsfField`."""

    render_mode: RenderMode = RenderMode.POSITION
    star_sample: Literal["gaia_sample_a", "run1_fwhm"] = "gaia_sample_a"
    chromatic: bool = True
    dcr: bool = True
    chip_noise: bool = False
    outlier_tails: bool = False
    seed: int = 20261212
    default_n_stars: int = 35
    tail_frac: float = OUTLIER_TAIL_FRAC


class MegaCamPsfField:
    """UNIONS MegaCam r-band `PsfField` wrapping a `PsfExField` with physical terms.

    Typical usage separates truth and fitted model cleanly:
    - `psf_true`: `MegaCamPsfConfig(render_mode=RenderMode.POSITION, star_sample="gaia_sample_a", chromatic=True, dcr=True, chip_noise=False, outlier_tails=False)`
    - `psf_model`: `MegaCamPsfConfig(render_mode=RenderMode.POSITION, star_sample="gaia_sample_a", chromatic=False, dcr=False, chip_noise=True, outlier_tails=True)`
    """

    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def __init__(
        self,
        base_psf: PsfExField,
        *,
        exposures: ExposureTable | None = None,
        config: MegaCamPsfConfig | None = None,
    ) -> None:
        self.base_psf = base_psf
        self.config = MegaCamPsfConfig() if config is None else config
        self.interpolant = base_psf.interpolant
        self.color_bounds = {"g_minus_i": (-0.5, 4.0), "z_true": (0.0, 3.0)}

        self._exp_meta: dict[tuple[int, int], tuple[float, float, int, int]] = {}
        if exposures is not None:
            exp_ids = exposures["exp_id"]
            ccd_ids = exposures["ccd_id"]
            airmasses = exposures["airmass"]
            zpas = exposures["zenith_pa"]
            nxs = exposures["naxis1"]
            nys = exposures["naxis2"]
            for i in range(len(exposures)):
                self._exp_meta[(int(exp_ids[i]), int(ccd_ids[i]))] = (
                    float(airmasses[i]),
                    float(zpas[i]),
                    int(nxs[i]),
                    int(nys[i]),
                )

        self._chip_poly_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._outlier_cache: dict[int, tuple[float, float, float, bool]] = {}

    def _get_chip_poly(self, exp_id: int, ccd_id: int) -> tuple[np.ndarray, np.ndarray]:
        key = (int(exp_id), int(ccd_id))
        if key not in self._chip_poly_cache:
            model = self.base_psf.get_model(exp_id, ccd_id)
            n_stars = model.accepted if model.accepted > 0 else self.config.default_n_stars
            self._chip_poly_cache[key] = draw_chip_polynomial_noise(
                exp_id, ccd_id, n_stars, seed=self.config.seed
            )
        return self._chip_poly_cache[key]

    def _get_outlier_residual(self, exp_id: int) -> tuple[float, float, float, bool]:
        eid = int(exp_id)
        if eid not in self._outlier_cache:
            self._outlier_cache[eid] = draw_outlier_exposure_residual(
                eid,
                seed=self.config.seed,
                tail_frac=self.config.tail_frac,
            )
        return self._outlier_cache[eid]

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str = BAND_R,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode | None = None,
    ) -> PsfStamp:
        """Evaluate the physical MegaCam r-band `PsfStamp` at `(ra, dec)`."""
        del flux
        mode = self.config.render_mode if render_mode is None else render_mode
        base_stamp = self.base_psf.eval(
            ra,
            dec,
            exp_id=exp_id,
            ccd_id=ccd_id,
            band=band,
            sed_id=sed_id,
            color=color,
            render_mode=mode,
        )

        # Extract z_true and g_minus_i from color mapping or scalar.
        z_true: float | None = None
        g_minus_i: float | None = None
        if isinstance(color, Mapping):
            if "z_true" in color and color["z_true"] is not None:
                z_true = float(color["z_true"])
            if "g_minus_i" in color and color["g_minus_i"] is not None:
                g_minus_i = float(color["g_minus_i"])
        elif color is not None:
            g_minus_i = float(color)

        dT_frac = 0.0
        de1 = 0.0
        de2 = 0.0

        # 1. Run-1 FWHM star-selection bias (absent in Gaia-seeded Sample A).
        if self.config.star_sample == "run1_fwhm":
            dT_frac += RUN1_STAR_SEL_DT_FRAC

        # 2. Chromatic PSF size (quasar-calibrated lambda^-0.73 in r-band).
        if self.config.chromatic:
            dT_frac += chromatic_size_frac(z_true=z_true, g_minus_i=g_minus_i, sed_id=sed_id)

        # 3. Zenith-axis differential chromatic refraction (1.35x Pickles amplitude).
        key = (int(exp_id), int(ccd_id))
        airmass, zenith_pa, nx, ny = self._exp_meta.get(key, (1.15, 0.0, CCD_NX, CCD_NY))
        if self.config.dcr and (z_true is not None or g_minus_i is not None):
            psf_T = estimate_stamp_T_arcsec2(base_stamp.image, base_stamp.pixel_scale)
            d1_dcr, d2_dcr = chromatic_dcr_shear(
                airmass=airmass,
                zenith_pa_deg=zenith_pa,
                psf_T_arcsec2=psf_T,
                z_true=z_true,
                g_minus_i=g_minus_i,
            )
            de1 += d1_dcr
            de2 += d2_dcr

        # 4. Same-chip star-count rho_1 polynomial noise (psf_model vs psf_true).
        if self.config.chip_noise:
            wcs = self.base_psf._wcs_cache.get(key)
            if wcs is not None:
                x0, y0 = wcs.all_world2pix(float(ra), float(dec), 0)
            else:
                x0, y0 = 0.5 * nx, 0.5 * ny
            c1, c2 = self._get_chip_poly(exp_id, ccd_id)
            n1, n2 = eval_chip_polynomial(float(x0), float(y0), c1, c2, nx=nx, ny=ny)
            de1 += n1
            de2 += n2

        # 5. Outlier-exposure heavy-tailed residuals.
        if self.config.outlier_tails:
            o1, o2, odT, _ = self._get_outlier_residual(exp_id)
            de1 += o1
            de2 += o2
            dT_frac += odT

        img = perturb_psf_stamp(
            base_stamp.image,
            base_stamp.pixel_scale,
            dT_frac=dT_frac,
            de1=de1,
            de2=de2,
            interpolant=self.interpolant,
        )
        return PsfStamp(
            image=img,
            pixel_scale=base_stamp.pixel_scale,
            includes_pixel=True,
            stamp_origin=StampOrigin.TRUE_CENTER,
            interpolant=self.interpolant,
            offset=base_stamp.offset,
        )
