"""Exposure-conditioned MegaCam PSF ellipticity closure model.

Decomposes real MegaCam PSF ellipticity `(e1, e2)` into physical components and
builds a predictive, night-grouped cross-validated ellipticity model that closes
the forward-model `PhysicalPsfField` / `GriddedPsfField` ellipticity gap
(`e_rms ~ 0.031 -> 0.045`) without per-exposure ad-hoc rescaling:

1. **Static focal-plane optical aberrations** across the 40-CCD MegaCam focal plane
   (per-CCD static template capturing astigmatism, coma, and trefoil).
2. **Zenith / DCR anisotropy** scaling as `tan^2(z) = airmass^2 - 1` along `phi_zen`.
3. **Exposure-level wind-shake / tracking ellipticity**: deterministic telemetry
   component conditioned on CFHT wind speed/direction, airmass, altitude, and
   dome azimuth, plus calibrated coherent per-exposure stochastic tracking variance
   `(sigma_track_e1, sigma_track_e2)` for forward-model mock realizations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from narcissus.images.psf.static_template import (
    StaticCcdTemplate,
    eval_static_ccd_template,
    fit_static_ccd_template,
)

__all__ = [
    "PsfEllipticityModel",
    "apply_ellipticity_shear_to_stamp",
    "decompose_megacam_psf_ellipticity",
    "fit_psf_ellipticity_model",
    "predict_psf_ellipticity",
    "sample_tracking_ellipticity",
]


def _telemetry_design_matrix(
    airmass: np.ndarray,
    phi_zen_rad: np.ndarray,
    wind_speed_mps: np.ndarray,
    phi_wind_rad: np.ndarray,
    dome_az_deg: np.ndarray,
) -> np.ndarray:
    """Build exposure-level telemetry design matrix for coherent `(e1, e2)` tracking/DCR.

    Columns (9 features):
      0: constant intercept
      1: tan^2(z) * cos(2 * phi_zen)   [DCR / zenith stretch e1]
      2: tan^2(z) * sin(2 * phi_zen)   [DCR / zenith stretch e2]
      3: wind_speed^2 * cos(2 * phi_wind) / 100  [wind-buffeting e1]
      4: wind_speed^2 * sin(2 * phi_wind) / 100  [wind-buffeting e2]
      5: wind_speed * cos(2 * phi_wind) / 10     [linear wind e1]
      6: wind_speed * sin(2 * phi_wind) / 10     [linear wind e2]
      7: cos(2 * dome_az)                        [telescope/dome flexure e1]
      8: sin(2 * dome_az)                        [telescope/dome flexure e2]
    """
    am = np.asarray(airmass, dtype=np.float64)
    pz = np.asarray(phi_zen_rad, dtype=np.float64)
    ws = np.nan_to_num(np.asarray(wind_speed_mps, dtype=np.float64), nan=5.0)
    ws = np.clip(ws, 0.0, 25.0)
    pw = np.nan_to_num(np.asarray(phi_wind_rad, dtype=np.float64), nan=0.0)
    da = np.radians(np.nan_to_num(np.asarray(dome_az_deg, dtype=np.float64), nan=0.0))

    tan2z = np.maximum(am * am - 1.0, 0.0)
    return np.column_stack(
        [
            np.ones_like(am),
            tan2z * np.cos(2.0 * pz),
            tan2z * np.sin(2.0 * pz),
            (ws * ws / 100.0) * np.cos(2.0 * pw),
            (ws * ws / 100.0) * np.sin(2.0 * pw),
            (ws / 10.0) * np.cos(2.0 * pw),
            (ws / 10.0) * np.sin(2.0 * pw),
            np.cos(2.0 * da),
            np.sin(2.0 * da),
        ]
    )


@dataclass(frozen=True)
class PsfEllipticityModel:
    """Exposure-conditioned MegaCam focal-plane PSF ellipticity model."""

    # Static 40-CCD focal-plane optical ellipticity template: shape (n_ccds, ny, nx, 2)
    static_grid: np.ndarray
    static_counts: np.ndarray
    n_ccds: int
    nx: int
    ny: int
    ccd_nx: float
    ccd_ny: float
    # Exposure-level telemetry regression weights for (e1, e2): shape (9,) each
    beta_e1: tuple[float, ...]
    beta_e2: tuple[float, ...]
    # Coherent per-exposure stochastic tracking/optics dispersion (residual after deterministic terms)
    sigma_track_e1: float
    sigma_track_e2: float
    corr_track_e12: float = 0.0
    # Residual intra-exposure focal-plane optical/atmospheric excess dispersion
    sigma_intra_excess_e1: float = 0.0
    sigma_intra_excess_e2: float = 0.0
    # Zenith-only DCR amplitude (for reporting & physical interpretation)
    zenith_e_coeff_tan2z: float = 0.0

    @property
    def static_template(self) -> StaticCcdTemplate:
        return StaticCcdTemplate(
            grid=self.static_grid,
            counts=self.static_counts,
            n_ccds=self.n_ccds,
            nx=self.nx,
            ny=self.ny,
            ccd_nx=self.ccd_nx,
            ccd_ny=self.ccd_ny,
        )

    def to_summary_dict(self) -> dict[str, object]:
        """Serialize scalar parameters and summary stats (without the full 3D grid)."""
        return {
            "n_ccds": int(self.n_ccds),
            "nx": int(self.nx),
            "ny": int(self.ny),
            "ccd_nx": float(self.ccd_nx),
            "ccd_ny": float(self.ccd_ny),
            "beta_e1": [float(x) for x in self.beta_e1],
            "beta_e2": [float(x) for x in self.beta_e2],
            "sigma_track_e1": float(self.sigma_track_e1),
            "sigma_track_e2": float(self.sigma_track_e2),
            "corr_track_e12": float(self.corr_track_e12),
            "sigma_intra_excess_e1": float(self.sigma_intra_excess_e1),
            "sigma_intra_excess_e2": float(self.sigma_intra_excess_e2),
            "zenith_e_coeff_tan2z": float(self.zenith_e_coeff_tan2z),
            "static_e_rms": float(
                np.sqrt(np.mean(self.static_grid[..., 0] ** 2 + self.static_grid[..., 1] ** 2))
            ),
        }


def predict_psf_ellipticity(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    airmass: np.ndarray,
    phi_zen_rad: np.ndarray,
    wind_speed_mps: np.ndarray,
    phi_wind_rad: np.ndarray,
    dome_az_deg: np.ndarray,
    model: PsfEllipticityModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict deterministic MegaCam PSF `(e1, e2)` from focal-plane position and telemetry."""
    static_e = eval_static_ccd_template(model.static_template, ccd, x, y)
    X = _telemetry_design_matrix(airmass, phi_zen_rad, wind_speed_mps, phi_wind_rad, dome_az_deg)
    b1 = np.asarray(model.beta_e1, dtype=np.float64)
    b2 = np.asarray(model.beta_e2, dtype=np.float64)
    e1_pred = static_e[:, 0] + X @ b1
    e2_pred = static_e[:, 1] + X @ b2
    return e1_pred, e2_pred


def sample_tracking_ellipticity(
    model: PsfEllipticityModel,
    n_exposures: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw coherent per-exposure stochastic wind-shake/tracking `(e1_track, e2_track)`."""
    s1 = max(float(model.sigma_track_e1), 0.0)
    s2 = max(float(model.sigma_track_e2), 0.0)
    rho = float(np.clip(model.corr_track_e12, -0.95, 0.95))
    z1 = rng.standard_normal(int(n_exposures))
    z2 = rng.standard_normal(int(n_exposures))
    e1 = s1 * z1
    e2 = s2 * (rho * z1 + np.sqrt(max(1.0 - rho * rho, 0.0)) * z2)
    return e1, e2


def _fit_ellipticity_core(
    exp_idx: np.ndarray,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    exp_airmass: np.ndarray,
    exp_phi_zen: np.ndarray,
    exp_wind_speed: np.ndarray,
    exp_phi_wind: np.ndarray,
    exp_dome_az: np.ndarray,
    n_ccds: int = 40,
    nx: int = 4,
    ny: int = 8,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 15.0,
    ridge: float = 1.0,
    base_sim_e_rms: float = 0.0,
) -> PsfEllipticityModel:
    """Fit static focal-plane template + exposure-level telemetry model + coherent tracking variance."""
    # Step 1: Compute per-exposure mean ellipticity to separate exposure-level tracking/DCR from static FP
    uniq_e, inv = np.unique(exp_idx, return_inverse=True)
    n_exp = len(uniq_e)
    counts_e = np.bincount(inv, minlength=n_exp).astype(np.float64)
    mean_e1_exp = np.bincount(inv, weights=e1, minlength=n_exp) / np.maximum(counts_e, 1.0)
    mean_e2_exp = np.bincount(inv, weights=e2, minlength=n_exp) / np.maximum(counts_e, 1.0)

    # Fit static focal-plane template on exposure-mean-subtracted ellipticities so tracking doesn't alias into optics
    e_centered = np.column_stack([e1 - mean_e1_exp[inv], e2 - mean_e2_exp[inv]])
    tpl = fit_static_ccd_template(
        ccd, x, y, e_centered,
        n_ccds=n_ccds, nx=nx, ny=ny, ccd_nx=ccd_nx, ccd_ny=ccd_ny, shrink_n0=shrink_n0,
    )
    static_e = eval_static_ccd_template(tpl, ccd, x, y)

    # Step 2: Re-evaluate per-exposure mean after removing static focal-plane footprint (handles uneven CCD coverage)
    r1_no_static = e1 - static_e[:, 0]
    r2_no_static = e2 - static_e[:, 1]
    exp_e1 = np.bincount(inv, weights=r1_no_static, minlength=n_exp) / np.maximum(counts_e, 1.0)
    exp_e2 = np.bincount(inv, weights=r2_no_static, minlength=n_exp) / np.maximum(counts_e, 1.0)

    X_exp = _telemetry_design_matrix(
        exp_airmass[uniq_e],
        exp_phi_zen[uniq_e],
        exp_wind_speed[uniq_e],
        exp_phi_wind[uniq_e],
        exp_dome_az[uniq_e],
    )
    reg = float(ridge) * np.eye(X_exp.shape[1])
    reg[0, 0] = 0.0
    beta_e1 = np.linalg.solve(X_exp.T @ X_exp + reg, X_exp.T @ exp_e1)
    beta_e2 = np.linalg.solve(X_exp.T @ X_exp + reg, X_exp.T @ exp_e2)

    # Zenith-aligned scalar DCR projection: <e_zen> = c_zen * tan^2(z)
    tan2z = np.maximum(exp_airmass[uniq_e] ** 2 - 1.0, 0.0)
    e_zen = exp_e1 * np.cos(2.0 * exp_phi_zen[uniq_e]) + exp_e2 * np.sin(2.0 * exp_phi_zen[uniq_e])
    denom_z = float(np.dot(tan2z, tan2z))
    c_zen = float(np.dot(tan2z, e_zen) / denom_z) if denom_z > 1e-12 else 0.0

    # Step 3: Coherent per-exposure tracking/optics residual variance (subtracting star shot noise)
    res_exp_e1 = exp_e1 - X_exp @ beta_e1
    res_exp_e2 = exp_e2 - X_exp @ beta_e2
    intra_e1 = r1_no_static - exp_e1[inv]
    intra_e2 = r2_no_static - exp_e2[inv]
    var_intra_e1 = float(np.mean(intra_e1 * intra_e1))
    var_intra_e2 = float(np.mean(intra_e2 * intra_e2))
    shot_var_1 = float(np.mean(var_intra_e1 / np.maximum(counts_e, 1.0)))
    shot_var_2 = float(np.mean(var_intra_e2 / np.maximum(counts_e, 1.0)))

    var_track_1 = max(float(np.var(res_exp_e1, ddof=1)) - shot_var_1, 0.0) if n_exp > 1 else 0.0
    var_track_2 = max(float(np.var(res_exp_e2, ddof=1)) - shot_var_2, 0.0) if n_exp > 1 else 0.0
    s1 = float(np.sqrt(var_track_1))
    s2 = float(np.sqrt(var_track_2))
    if s1 > 1e-9 and s2 > 1e-9 and n_exp > 2:
        cov12 = float(np.cov(res_exp_e1, res_exp_e2)[0, 1])
        rho12 = float(np.clip(cov12 / (s1 * s2), -0.95, 0.95))
    else:
        rho12 = 0.0

    # Excess intra-exposure dispersion beyond baseline atmosphere+optics physical sim (if provided)
    base_var_per_comp = 0.5 * float(base_sim_e_rms) ** 2
    sig_intra_ex_1 = float(np.sqrt(max(var_intra_e1 - base_var_per_comp, 0.0)))
    sig_intra_ex_2 = float(np.sqrt(max(var_intra_e2 - base_var_per_comp, 0.0)))

    return PsfEllipticityModel(
        static_grid=tpl.grid.copy(),
        static_counts=tpl.counts.copy(),
        n_ccds=tpl.n_ccds,
        nx=tpl.nx,
        ny=tpl.ny,
        ccd_nx=tpl.ccd_nx,
        ccd_ny=tpl.ccd_ny,
        beta_e1=tuple(float(v) for v in beta_e1),
        beta_e2=tuple(float(v) for v in beta_e2),
        sigma_track_e1=s1,
        sigma_track_e2=s2,
        corr_track_e12=rho12,
        sigma_intra_excess_e1=sig_intra_ex_1,
        sigma_intra_excess_e2=sig_intra_ex_2,
        zenith_e_coeff_tan2z=c_zen,
    )


def decompose_megacam_psf_ellipticity(
    exp_idx: np.ndarray,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    exp_airmass: np.ndarray,
    exp_phi_zen: np.ndarray,
    exp_wind_speed: np.ndarray,
    exp_phi_wind: np.ndarray,
    exp_dome_az: np.ndarray,
    model: PsfEllipticityModel,
) -> dict[str, float | int]:
    """Decompose total PSF ellipticity variance `<e1^2 + e2^2>` into physical components.

    All quantities are evaluated on the supplied star sample (typically out-of-fold
    predictions for strict CV hygiene).
    """
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    exp_idx = np.asarray(exp_idx, dtype=np.int64)

    var_tot = float(np.mean(e1 * e1 + e2 * e2))
    static_e = eval_static_ccd_template(model.static_template, ccd, x, y)
    s1, s2 = static_e[:, 0], static_e[:, 1]

    # Telemetry predictions per star
    X_star = _telemetry_design_matrix(
        exp_airmass[exp_idx],
        exp_phi_zen[exp_idx],
        exp_wind_speed[exp_idx],
        exp_phi_wind[exp_idx],
        exp_dome_az[exp_idx],
    )
    b1 = np.asarray(model.beta_e1, dtype=np.float64)
    b2 = np.asarray(model.beta_e2, dtype=np.float64)
    # Zenith-only sub-component (columns 1, 2)
    zen1 = X_star[:, 1:3] @ b1[1:3]
    zen2 = X_star[:, 1:3] @ b2[1:3]
    # Wind + dome telemetry sub-component (columns 0, 3..8)
    tel1 = X_star @ b1
    tel2 = X_star @ b2
    wind1 = tel1 - zen1
    wind2 = tel2 - zen2

    # Residual after deterministic (static + telemetry) model
    res1 = e1 - s1 - tel1
    res2 = e2 - s2 - tel2

    # Separate residual into coherent per-exposure tracking/optics vs intra-exposure
    uniq_e, inv = np.unique(exp_idx, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq_e)).astype(np.float64)
    coh1 = (np.bincount(inv, weights=res1, minlength=len(uniq_e)) / np.maximum(counts, 1.0))[inv]
    coh2 = (np.bincount(inv, weights=res2, minlength=len(uniq_e)) / np.maximum(counts, 1.0))[inv]
    intra1 = res1 - coh1
    intra2 = res2 - coh2

    var_static = float(np.mean(s1 * s1 + s2 * s2))
    var_zen = float(np.mean(zen1 * zen1 + zen2 * zen2))
    var_wind = float(np.mean(wind1 * wind1 + wind2 * wind2))
    var_det = float(np.mean((s1 + tel1) ** 2 + (s2 + tel2) ** 2))
    var_res_after_det = float(np.mean(res1 * res1 + res2 * res2))
    var_coh_track = float(np.mean(coh1 * coh1 + coh2 * coh2))
    var_intra = float(np.mean(intra1 * intra1 + intra2 * intra2))

    return {
        "n_stars": int(len(e1)),
        "n_exposures": int(len(uniq_e)),
        "e_rms_total": float(np.sqrt(var_tot)),
        "var_total": var_tot,
        "var_static_fp": var_static,
        "e_rms_static_fp": float(np.sqrt(var_static)),
        "frac_var_static_fp": float(var_static / max(var_tot, 1e-12)),
        "var_zenith_dcr": var_zen,
        "e_rms_zenith_dcr": float(np.sqrt(var_zen)),
        "frac_var_zenith_dcr": float(var_zen / max(var_tot, 1e-12)),
        "var_wind_telemetry": var_wind,
        "e_rms_wind_telemetry": float(np.sqrt(var_wind)),
        "frac_var_wind_telemetry": float(var_wind / max(var_tot, 1e-12)),
        "var_deterministic_total": var_det,
        "r2_deterministic": float(1.0 - var_res_after_det / max(var_tot, 1e-12)),
        "var_coherent_tracking_resid": var_coh_track,
        "e_rms_coherent_tracking_resid": float(np.sqrt(var_coh_track)),
        "frac_var_coherent_tracking_resid": float(var_coh_track / max(var_tot, 1e-12)),
        "var_intra_exposure_atm_opt": var_intra,
        "e_rms_intra_exposure_atm_opt": float(np.sqrt(var_intra)),
        "frac_var_intra_exposure_atm_opt": float(var_intra / max(var_tot, 1e-12)),
    }


def fit_psf_ellipticity_model(
    exp_idx: np.ndarray,
    night_id: np.ndarray,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    exp_airmass: np.ndarray,
    exp_phi_zen: np.ndarray,
    exp_wind_speed: np.ndarray,
    exp_phi_wind: np.ndarray,
    exp_dome_az: np.ndarray,
    n_folds: int = 5,
    n_ccds: int = 40,
    nx: int = 4,
    ny: int = 8,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 15.0,
    ridge: float = 1.0,
    base_sim_e_rms: float = 0.0,
) -> tuple[PsfEllipticityModel, dict[str, object], list[PsfEllipticityModel], np.ndarray]:
    """Fit `PsfEllipticityModel` with strict night-grouped K-fold cross-validation.

    Returns ``(full_model, cv_diagnostics, fold_models, star_fold_id)`` so callers
    can apply strictly out-of-sample fold models to held-out exposures with zero
    night leakage.
    """
    exp_idx = np.asarray(exp_idx, dtype=np.int64)
    night_id = np.asarray(night_id, dtype=np.int64)
    ccd = np.asarray(ccd, dtype=np.int64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)

    full_model = _fit_ellipticity_core(
        exp_idx, ccd, x, y, e1, e2,
        exp_airmass=exp_airmass, exp_phi_zen=exp_phi_zen,
        exp_wind_speed=exp_wind_speed, exp_phi_wind=exp_phi_wind, exp_dome_az=exp_dome_az,
        n_ccds=n_ccds, nx=nx, ny=ny, ccd_nx=ccd_nx, ccd_ny=ccd_ny,
        shrink_n0=shrink_n0, ridge=ridge, base_sim_e_rms=base_sim_e_rms,
    )

    uniq_nights = np.unique(night_id)
    k_folds = min(int(n_folds), len(uniq_nights))
    fold_nights = np.array_split(uniq_nights, k_folds)

    e1_pred_oof = np.empty_like(e1)
    e2_pred_oof = np.empty_like(e2)
    static1_oof = np.empty_like(e1)
    static2_oof = np.empty_like(e2)
    star_fold_id = np.full(len(e1), -1, dtype=np.int64)
    fold_models: list[PsfEllipticityModel] = []

    for fi, fn in enumerate(fold_nights):
        test_m = np.isin(night_id, fn)
        train_m = ~test_m
        star_fold_id[test_m] = fi
        fm = _fit_ellipticity_core(
            exp_idx[train_m], ccd[train_m], x[train_m], y[train_m], e1[train_m], e2[train_m],
            exp_airmass=exp_airmass, exp_phi_zen=exp_phi_zen,
            exp_wind_speed=exp_wind_speed, exp_phi_wind=exp_phi_wind, exp_dome_az=exp_dome_az,
            n_ccds=n_ccds, nx=nx, ny=ny, ccd_nx=ccd_nx, ccd_ny=ccd_ny,
            shrink_n0=shrink_n0, ridge=ridge, base_sim_e_rms=base_sim_e_rms,
        )
        fold_models.append(fm)
        p1, p2 = predict_psf_ellipticity(
            ccd[test_m], x[test_m], y[test_m],
            airmass=exp_airmass[exp_idx[test_m]],
            phi_zen_rad=exp_phi_zen[exp_idx[test_m]],
            wind_speed_mps=exp_wind_speed[exp_idx[test_m]],
            phi_wind_rad=exp_phi_wind[exp_idx[test_m]],
            dome_az_deg=exp_dome_az[exp_idx[test_m]],
            model=fm,
        )
        e1_pred_oof[test_m] = p1
        e2_pred_oof[test_m] = p2
        st_e = eval_static_ccd_template(fm.static_template, ccd[test_m], x[test_m], y[test_m])
        static1_oof[test_m] = st_e[:, 0]
        static2_oof[test_m] = st_e[:, 1]

    var_tot = float(np.mean(e1 * e1 + e2 * e2))
    res1_oof = e1 - e1_pred_oof
    res2_oof = e2 - e2_pred_oof
    var_res_oof = float(np.mean(res1_oof ** 2 + res2_oof ** 2))
    var_static_oof = float(np.mean(static1_oof ** 2 + static2_oof ** 2))
    res1_static_only = e1 - static1_oof
    res2_static_only = e2 - static2_oof
    var_res_static_only = float(np.mean(res1_static_only ** 2 + res2_static_only ** 2))

    # Coherent per-exposure tracking residual on OOF residuals
    uniq_e, inv = np.unique(exp_idx, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq_e)).astype(np.float64)
    coh1_oof = (np.bincount(inv, weights=res1_oof, minlength=len(uniq_e)) / np.maximum(counts, 1.0))[inv]
    coh2_oof = (np.bincount(inv, weights=res2_oof, minlength=len(uniq_e)) / np.maximum(counts, 1.0))[inv]
    intra1_oof = res1_oof - coh1_oof
    intra2_oof = res2_oof - coh2_oof

    cv_diag: dict[str, object] = {
        "n_stars": int(len(e1)),
        "n_exposures": int(len(uniq_e)),
        "n_nights": int(len(uniq_nights)),
        "n_folds": int(k_folds),
        "e_rms_real": float(np.sqrt(var_tot)),
        "var_total": var_tot,
        "oof_r2_static_only": float(1.0 - var_res_static_only / max(var_tot, 1e-12)),
        "oof_r2_full_deterministic": float(1.0 - var_res_oof / max(var_tot, 1e-12)),
        "oof_e_rms_static_fp": float(np.sqrt(var_static_oof)),
        "oof_e_rms_det_pred": float(np.sqrt(np.mean(e1_pred_oof ** 2 + e2_pred_oof ** 2))),
        "oof_e_rms_resid_after_det": float(np.sqrt(var_res_oof)),
        "oof_e_rms_coherent_tracking": float(np.sqrt(np.mean(coh1_oof ** 2 + coh2_oof ** 2))),
        "oof_e_rms_intra_exposure": float(np.sqrt(np.mean(intra1_oof ** 2 + intra2_oof ** 2))),
        "oof_corr_e1": float(np.corrcoef(e1, e1_pred_oof)[0, 1]),
        "oof_corr_e2": float(np.corrcoef(e2, e2_pred_oof)[0, 1]),
        "fold_sigma_track_e1": [float(fm.sigma_track_e1) for fm in fold_models],
        "fold_sigma_track_e2": [float(fm.sigma_track_e2) for fm in fold_models],
        "fold_zenith_coeff_tan2z": [float(fm.zenith_e_coeff_tan2z) for fm in fold_models],
    }
    return full_model, cv_diag, fold_models, star_fold_id


def apply_ellipticity_shear_to_stamp(
    stamp: np.ndarray,
    de1: float,
    de2: float,
    *,
    pixel_scale: float = 0.187,
) -> np.ndarray:
    """Apply a small physical optical/tracking shear `(de1, de2)` to a unit-sum PSF stamp.

    Uses GalSim `InterpolatedImage` with `Lanczos(15)` so the PSF size `T` is preserved
    to second order while adding `(de1, de2)` cleanly in the stamp's coordinate frame.
    """
    g1 = float(np.clip(de1, -0.35, 0.35))
    g2 = float(np.clip(de2, -0.35, 0.35))
    if abs(g1) < 1e-7 and abs(g2) < 1e-7:
        arr = np.asarray(stamp, dtype=np.float64)
        tot = float(arr.sum())
        return arr / tot if tot > 0.0 else arr.copy()

    import galsim

    arr = np.ascontiguousarray(stamp, dtype=np.float64)
    ny, nx = arr.shape
    obj = galsim.InterpolatedImage(
        galsim.Image(arr, scale=float(pixel_scale)),
        normalization="flux",
        x_interpolant=galsim.Lanczos(15),
    ).shear(g1=g1, g2=g2)
    out = obj.drawImage(nx=nx, ny=ny, scale=float(pixel_scale), method="no_pixel").array.astype(np.float64)
    tot = float(out.sum())
    return out / tot if tot > 0.0 else out
