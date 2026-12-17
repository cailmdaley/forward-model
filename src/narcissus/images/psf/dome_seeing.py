"""Exposure-conditioned MegaCam dome-seeing & physical PSF calibration utilities.

Maps CFHT/Maunakea exposure telemetry `(DIMM, MASS, airmass, alt, az, wind)` to a
predictive, out-of-sample `PhysicalPsfConfig` / `GriddedPsfField` without per-exposure
ad-hoc size rescaling:

1. External MKWC DIMM seeing only partially correlates with the CFHT focal-plane beam
   while dome/mirror turbulence adds a quadrature floor `FWHM_dome` that varies with
   airmass (and optionally DIMM).
2. `fit_dome_seeing_model` fits the exposure-conditioned quadratic size transfer
   ``T_pred = atm_scale * T_atm(DIMM, airmass) + T_dome0 + c_X * (X^1.2 - 1) + c_D * (DIMM^2 - DIMM_0^2)``
   using strict grouped-by-night cross-validation, returning `DomeSeeingModel` and
   out-of-sample `T_pred / T_real` diagnostics.
3. `predict_dome_seeing_fwhm` converts the conditioned excess `T_dome` to an equivalent
   dome-layer seeing `FWHM_dome` [arcsec] and `j_dome = cn2_from_seeing(FWHM_dome)` for
   `PhysicalPsfConfig` -> `render_physical_psf_grid` -> `GriddedPsfField`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from narcissus.images.psf.physical import (
    AtmosphereConfig,
    OpticsConfig,
    PhysicalPsfConfig,
    SiteConfig,
    cn2_from_seeing,
)

__all__ = [
    "DomeSeeingModel",
    "build_conditioned_physical_psf_config",
    "fit_dome_seeing_model",
    "predict_dome_seeing_fwhm",
    "predict_exposure_T_arcsec2",
]

_FWHM_TO_T_FACTOR = 2.0 / (2.3548200450309493**2)  # T = 2 * sigma^2 = (2 / 2.3548^2) * FWHM^2


@dataclass(frozen=True)
class DomeSeeingModel:
    """Exposure-conditioned MegaCam dome-seeing and atmospheric coupling model."""

    atm_scale: float = 0.55
    t_dome0_arcsec2: float = 0.085
    coeff_airmass_arcsec2: float = 0.040
    coeff_dimm2_arcsec2: float = 0.0
    dimm_ref_arcsec: float = 0.60
    fwhm_dome_min_arcsec: float = 0.12
    zenith_e_coeff_tan2z: float = 0.0
    astig_field: float = 0.25
    astig_const: tuple[float, float] = (0.04, 0.04)
    defocus_curv: float = 0.10
    night_state: tuple[float, float, float] = (0.06, 0.08, -0.05)

    @property
    def fwhm_dome0_arcsec(self) -> float:
        return float(np.sqrt(max(self.t_dome0_arcsec2, 0.0) / _FWHM_TO_T_FACTOR))

    def to_dict(self) -> dict[str, object]:
        return {
            "atm_scale": float(self.atm_scale),
            "t_dome0_arcsec2": float(self.t_dome0_arcsec2),
            "fwhm_dome0_arcsec": self.fwhm_dome0_arcsec,
            "coeff_airmass_arcsec2": float(self.coeff_airmass_arcsec2),
            "coeff_dimm2_arcsec2": float(self.coeff_dimm2_arcsec2),
            "dimm_ref_arcsec": float(self.dimm_ref_arcsec),
            "fwhm_dome_min_arcsec": float(self.fwhm_dome_min_arcsec),
            "zenith_e_coeff_tan2z": float(self.zenith_e_coeff_tan2z),
            "astig_field": float(self.astig_field),
            "astig_const": [float(self.astig_const[0]), float(self.astig_const[1])],
            "defocus_curv": float(self.defocus_curv),
            "night_state": [float(x) for x in self.night_state],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> DomeSeeingModel:
        ac = data.get("astig_const", [0.04, 0.04])
        ns = data.get("night_state", [0.06, 0.08, -0.05])
        return cls(
            atm_scale=float(data["atm_scale"]),
            t_dome0_arcsec2=float(data["t_dome0_arcsec2"]),
            coeff_airmass_arcsec2=float(data["coeff_airmass_arcsec2"]),
            coeff_dimm2_arcsec2=float(data.get("coeff_dimm2_arcsec2", 0.0)),
            dimm_ref_arcsec=float(data.get("dimm_ref_arcsec", 0.60)),
            fwhm_dome_min_arcsec=float(data.get("fwhm_dome_min_arcsec", 0.12)),
            zenith_e_coeff_tan2z=float(data.get("zenith_e_coeff_tan2z", 0.0)),
            astig_field=float(data.get("astig_field", 0.25)),
            astig_const=(float(ac[0]), float(ac[1])),
            defocus_curv=float(data.get("defocus_curv", 0.10)),
            night_state=(float(ns[0]), float(ns[1]), float(ns[2])),
        )


def predict_dome_seeing_fwhm(
    dimm_arcsec: float | np.ndarray,
    airmass: float | np.ndarray,
    model: DomeSeeingModel,
) -> np.ndarray | float:
    """Predict equivalent dome-layer seeing `FWHM_dome` [arcsec] from `(DIMM, airmass)`."""
    scalar = np.ndim(dimm_arcsec) == 0 and np.ndim(airmass) == 0
    d = np.asarray(dimm_arcsec, dtype=np.float64)
    x = np.asarray(airmass, dtype=np.float64)
    t_dome = (
        float(model.t_dome0_arcsec2)
        + float(model.coeff_airmass_arcsec2) * (np.maximum(x, 1.0) ** 1.2 - 1.0)
        + float(model.coeff_dimm2_arcsec2) * (d * d - float(model.dimm_ref_arcsec) ** 2)
    )
    t_min = _FWHM_TO_T_FACTOR * (float(model.fwhm_dome_min_arcsec) ** 2)
    fwhm = np.sqrt(np.maximum(t_dome, t_min) / _FWHM_TO_T_FACTOR)
    return float(fwhm) if scalar else fwhm


def predict_exposure_T_arcsec2(
    t_atm_arcsec2: float | np.ndarray,
    dimm_arcsec: float | np.ndarray,
    airmass: float | np.ndarray,
    model: DomeSeeingModel,
) -> np.ndarray | float:
    """Predict total exposure PSF size `T_pred` [arcsec^2] from atmosphere-only `T_atm` and telemetry."""
    scalar = np.ndim(t_atm_arcsec2) == 0 and np.ndim(dimm_arcsec) == 0 and np.ndim(airmass) == 0
    t_atm = np.asarray(t_atm_arcsec2, dtype=np.float64)
    fwhm_d = np.asarray(predict_dome_seeing_fwhm(dimm_arcsec, airmass, model), dtype=np.float64)
    t_pred = float(model.atm_scale) * t_atm + _FWHM_TO_T_FACTOR * (fwhm_d ** 2)
    return float(t_pred) if scalar else t_pred


def _fit_ridge_params(
    t_atm: np.ndarray,
    dimm: np.ndarray,
    airmass: np.ndarray,
    t_real: np.ndarray,
    *,
    dimm_ref: float,
    fit_dimm2: bool,
    ridge: float = 1e-4,
) -> tuple[float, float, float, float]:
    """Fit nonnegative/regularized linear size model `T_real ~ atm_scale * T_atm + t_dome0 + c_X*(X^1.2-1) + c_D*(D^2-D0^2)`."""
    x_term = np.maximum(airmass, 1.0) ** 1.2 - 1.0
    if fit_dimm2:
        d_term = dimm * dimm - dimm_ref * dimm_ref
        X = np.column_stack([t_atm, np.ones_like(t_atm), x_term, d_term])
    else:
        X = np.column_stack([t_atm, np.ones_like(t_atm), x_term])

    # Unbiased least squares on T_real (avoiding the 1/T_real Jensen downward bias on T_pred/T_real).
    reg = ridge * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    reg[1, 1] = 0.0
    beta = np.linalg.solve(X.T @ X + reg, X.T @ t_real)
    atm_scale = float(np.clip(beta[0], 0.15, 1.50))
    t_dome0 = float(np.clip(beta[1], 0.005, 0.30))
    c_x = float(beta[2])
    c_d = float(beta[3]) if fit_dimm2 else 0.0
    return atm_scale, t_dome0, c_x, c_d


def fit_dome_seeing_model(
    dimm_arcsec: np.ndarray,
    airmass: np.ndarray,
    t_real_arcsec2: np.ndarray,
    t_atm_arcsec2: np.ndarray,
    *,
    night_id: np.ndarray | None = None,
    n_folds: int = 5,
    fit_dimm2: bool = False,
    fwhm_dome_min_arcsec: float = 0.12,
    ridge: float = 1e-4,
) -> tuple[DomeSeeingModel, dict[str, object]]:
    """Fit an exposure-conditioned `DomeSeeingModel` with strict grouped-by-night cross-validation.

    Returns the full-sample `DomeSeeingModel` and a diagnostics dict containing out-of-sample
    cross-validated `T_pred`, `ratio_T_pred_to_real`, median/IQR/RMS metrics, and fold models.
    """
    dimm = np.asarray(dimm_arcsec, dtype=np.float64)
    am = np.asarray(airmass, dtype=np.float64)
    t_real = np.asarray(t_real_arcsec2, dtype=np.float64)
    t_atm = np.asarray(t_atm_arcsec2, dtype=np.float64)
    n_exp = len(dimm)
    if not (len(am) == len(t_real) == len(t_atm) == n_exp):
        raise ValueError("Input arrays must share identical length")
    if n_exp < 4:
        raise ValueError(f"Need at least 4 exposures to fit dome-seeing model, got {n_exp}")

    dimm_ref = float(np.median(dimm))
    atm_s, td0, cx, cd = _fit_ridge_params(
        t_atm, dimm, am, t_real, dimm_ref=dimm_ref, fit_dimm2=fit_dimm2, ridge=ridge
    )
    full_model = DomeSeeingModel(
        atm_scale=atm_s,
        t_dome0_arcsec2=td0,
        coeff_airmass_arcsec2=cx,
        coeff_dimm2_arcsec2=cd,
        dimm_ref_arcsec=dimm_ref,
        fwhm_dome_min_arcsec=float(fwhm_dome_min_arcsec),
    )

    # Group folds by night_id when provided so no night leaks across train/test.
    if night_id is None:
        groups = np.arange(n_exp, dtype=np.int64)
    else:
        groups = np.asarray(night_id, dtype=np.int64)
    uniq_g = np.unique(groups)
    k_folds = min(int(n_folds), len(uniq_g))
    fold_groups = np.array_split(uniq_g, k_folds)

    t_pred_oof = np.empty(n_exp, dtype=np.float64)
    fwhm_dome_oof = np.empty(n_exp, dtype=np.float64)
    fold_models: list[dict[str, object]] = []
    for fg in fold_groups:
        test_m = np.isin(groups, fg)
        train_m = ~test_m
        fa, ftd, fcx, fcd = _fit_ridge_params(
            t_atm[train_m], dimm[train_m], am[train_m], t_real[train_m],
            dimm_ref=dimm_ref, fit_dimm2=fit_dimm2, ridge=ridge,
        )
        fm = DomeSeeingModel(
            atm_scale=fa,
            t_dome0_arcsec2=ftd,
            coeff_airmass_arcsec2=fcx,
            coeff_dimm2_arcsec2=fcd,
            dimm_ref_arcsec=dimm_ref,
            fwhm_dome_min_arcsec=float(fwhm_dome_min_arcsec),
        )
        t_pred_oof[test_m] = predict_exposure_T_arcsec2(t_atm[test_m], dimm[test_m], am[test_m], fm)
        fwhm_dome_oof[test_m] = predict_dome_seeing_fwhm(dimm[test_m], am[test_m], fm)
        fold_models.append(fm.to_dict())

    ratio_oof = t_pred_oof / t_real
    ratio_atm = t_atm / t_real
    diag: dict[str, object] = {
        "n_exposures": int(n_exp),
        "n_nights": int(len(uniq_g)),
        "n_folds": int(k_folds),
        "t_pred_oof_arcsec2": t_pred_oof,
        "fwhm_dome_oof_arcsec": fwhm_dome_oof,
        "ratio_oof": ratio_oof,
        "median_ratio_atm": float(np.median(ratio_atm)),
        "rms_frac_err_atm": float(np.sqrt(np.mean((ratio_atm - 1.0) ** 2))),
        "median_ratio_oof": float(np.median(ratio_oof)),
        "iqr_ratio_oof": float(np.percentile(ratio_oof, 75) - np.percentile(ratio_oof, 25)),
        "rms_frac_err_oof": float(np.sqrt(np.mean((ratio_oof - 1.0) ** 2))),
        "fold_models": fold_models,
    }
    return full_model, diag


def build_conditioned_physical_psf_config(
    ra0_deg: float,
    dec0_deg: float,
    *,
    dimm_arcsec: float,
    mass_arcsec: float,
    airmass: float,
    alt_deg: float,
    az_deg: float,
    dome_model: DomeSeeingModel,
    wind_speed_mps: float = 6.0,
    wind_dir_deg: float = 90.0,
    exptime_s: float = 60.0,
    n_photons: int = 100_000,
    stamp_size: int = 33,
    seed: int = 0,
    site: SiteConfig = SiteConfig(),
) -> PhysicalPsfConfig:
    """Build a calibrated `PhysicalPsfConfig` from exposure telemetry and a `DomeSeeingModel`.

    Maps the fitted size coupling `atm_scale` into Kolmogorov $C_n^2$ scaling via
    ``atm_scale_cn2 = atm_scale**(5/6)`` (since Kolmogorov $T \\propto (C_n^2)^{6/5}$)
    and sets ``j_dome = cn2_from_seeing(FWHM_dome(DIMM, airmass))`` with zero per-exposure
    ad-hoc rescaling.
    """
    fwhm_dome = float(predict_dome_seeing_fwhm(dimm_arcsec, airmass, dome_model))
    # Kolmogorov T scales as (Cn2)^(6/5), so scaling T_atm by atm_scale scales Cn2 by atm_scale^(5/6).
    atm_cn2_scale = float(max(dome_model.atm_scale, 0.05) ** (5.0 / 6.0))
    atm = AtmosphereConfig(
        airmass=float(airmass),
        alt_deg=float(alt_deg),
        az_deg=float(az_deg),
        exptime_s=float(exptime_s),
        dimm_seeing_arcsec=float(dimm_arcsec),
        mass_seeing_arcsec=float(mass_arcsec),
        wind_speed_mps=float(wind_speed_mps),
        wind_dir_deg=float(wind_dir_deg),
        atm_scale=atm_cn2_scale,
        include_free=True,
        include_ground=True,
        include_dome=True,
    )
    optics = OpticsConfig(
        defocus_curv=float(dome_model.defocus_curv),
        astig_const=dome_model.astig_const,
        astig_field=float(dome_model.astig_field),
        night_state=dome_model.night_state,
    )
    return PhysicalPsfConfig(
        ra0_deg=float(ra0_deg),
        dec0_deg=float(dec0_deg),
        site=site,
        atmosphere=atm,
        optics=optics,
        j_dome=cn2_from_seeing(fwhm_dome),
        n_photons=int(n_photons),
        stamp_size=int(stamp_size),
        seed=int(seed),
    )
