"""Differentiable UNIONS MegaCam selection & weight optimisation (`genshear` vs `metacal`).

Couples `narcissus.observe.selection.selected_sample` (exact 3D MDN quadrature
and forward-mode lensing JVPs) to a 15-parameter UNIONS `4,582.4 deg²` S1–S4
cosmic-shear Fisher forecast (`narcissus.cosmology.spectra.angular_cls`) under
UNIONS-anchored selection-dependent calibration priors, and provides held-out
Balrog sheared-arm oracle closure utilities.

Explicitly framed for UNIONS 3x2pt & forward-model catalogue understanding
(strictly synthetic/injected Balrog + Euclid DR1 morphology + Fisher forecasts;
zero real UNIONS galaxy shear, zero unblinded cosmology, zero Euclid Q1).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float
import numpy as np
from scipy.optimize import minimize

from ..cosmology import spectra, theory
from . import selection, transfer

__all__ = [
    "UNIONS_AREA_DEG2",
    "UNIONS_FSKY",
    "UNIONS_FIDUCIAL_NEFF",
    "UNIONS_FIDUCIAL_ZMEAN",
    "ARCMIN2_PER_SR",
    "UnionsCalibrationPrior",
    "UnionsFisherSpec",
    "unions_prior_for_estimator",
    "default_unions_fisher_spec",
    "unions_summary_moments",
    "unions_cuts_bounds",
    "quadratic_log_weight",
    "unions_calibration_sigmas",
    "unions_fisher_metrics",
    "build_selection_objective",
    "optimise_global_cuts",
    "optimise_smooth_weights",
    "evaluate_balrog_oracle",
]

UNIONS_AREA_DEG2: float = 4582.408065107405
UNIONS_FSKY: float = UNIONS_AREA_DEG2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)
UNIONS_FIDUCIAL_NEFF: tuple[float, float, float, float] = (
    0.746761126,
    0.938432918,
    1.015497772,
    1.379770217,
)
UNIONS_FIDUCIAL_ZMEAN: tuple[float, float, float, float] = (
    0.2832,
    0.4508,
    0.6180,
    0.9228,
)
ARCMIN2_PER_SR: float = (180.0 * 60.0 / math.pi) ** 2


@dataclass(frozen=True)
class UnionsCalibrationPrior:
    """Selection-dependent photo-z and shear calibration prior widths.

    For each tomographic bin ``b``:

    - ``sigma_dz[b] = sqrt(sigma_z0^2 + (c_z * <exp((mag_r - r_z0) / dr_z)>_b)^2)``
    - ``sigma_m[b]  = sqrt(sigma_m0^2 + (c_psf * <0.5 / T_ratio>_b)^2 + (c_snr * <10 / s2n>_b)^2)``

    Because both depend on sample-averaged measured properties rather than
    scalar cut thresholds, they apply identically to global cuts, smooth
    per-object weights, and the held-out Balrog oracle.
    """

    name: str
    sigma_z0: float = 0.012
    c_z: float = 0.0085
    r_z0: float = 23.2
    dr_z: float = 0.85
    sigma_m0: float = 0.0030
    c_psf: float = 0.0080
    c_snr: float = 0.0150
    fiducial_cuts: tuple[float, float, float] = (24.5, 10.0, 0.707)
    cut_lo: tuple[float, float, float] = (21.8, 10.0, 0.40)
    cut_hi: tuple[float, float, float] = (24.8, 45.0, 2.20)


def unions_prior_for_estimator(estimator: str) -> UnionsCalibrationPrior:
    """Return UNIONS Waves 8–12 anchored calibration prior for ``gs_0.4_smooth`` or ``mcal_0.707``."""
    if estimator == "gs_0.4_smooth":
        # Anchored to Waves 9–11: sub-0.5% S1–S4 Balrog m precision, decoupled-centroid
        # PSF leakage immunity (<0.07% in S4), and <0.018% 2-color chromatic residual.
        return UnionsCalibrationPrior(
            name="gs_0.4_smooth",
            sigma_z0=0.012,
            c_z=0.0085,
            r_z0=23.2,
            dr_z=0.85,
            sigma_m0=0.0025,
            c_psf=0.0045,
            c_snr=0.0095,
            fiducial_cuts=(24.5, 10.0, 0.40),
            cut_lo=(21.8, 10.0, 0.40),
            cut_hi=(24.8, 45.0, 2.20),
        )
    if estimator == "mcal_0.707":
        # Anchored to Waves 9–10: 1.3–1.8% S1–S4 Balrog m precision and residual S4
        # internal-centroid PSF-leakage / low-S/N blend sensitivity.
        return UnionsCalibrationPrior(
            name="mcal_0.707",
            sigma_z0=0.012,
            c_z=0.0085,
            r_z0=23.2,
            dr_z=0.85,
            sigma_m0=0.0040,
            c_psf=0.0120,
            c_snr=0.0220,
            fiducial_cuts=(24.5, 10.0, 0.707),
            cut_lo=(21.8, 10.0, 0.50),
            cut_hi=(24.8, 45.0, 2.20),
        )
    raise ValueError(f"Unknown UNIONS estimator {estimator!r}; expected 'gs_0.4_smooth' or 'mcal_0.707'.")


@dataclass(frozen=True)
class UnionsFisherSpec:
    """Configuration for the 15-parameter UNIONS S1–S4 cosmic-shear Fisher forecast."""

    area_deg2: float = UNIONS_AREA_DEG2
    n_bins: int = 4
    ell_min: float = 30.0
    ell_max: float = 1500.0
    n_ell: int = 20
    # Fiducial cosmology matching UNIONS River 4 analysis_cosmology.json
    s8: float = 0.8315235483585296
    omega_m: float = 0.3153
    h: float = 0.6736
    n_s: float = 0.9649
    omega_b: float = 0.0493
    a_ia: float = 0.5
    eta_ia: float = 0.0
    # Wide cosmological & IA priors matching docs/studies/selection-optimisation.md
    prior_s8: float = 1e3
    prior_omega_m: float = 1e3
    prior_h: float = 0.05
    prior_n_s: float = 0.05
    prior_omega_b: float = 0.005
    prior_a_ia: float = 2.0
    prior_eta_ia: float = 3.0


def default_unions_fisher_spec(n_ell: int = 20) -> UnionsFisherSpec:
    """Return the fiducial UNIONS `4,582.4 deg²` S1–S4 Fisher forecast specification."""
    return UnionsFisherSpec(n_ell=n_ell)


def _ell_grid(spec: UnionsFisherSpec) -> tuple[np.ndarray, np.ndarray]:
    edges = np.geomspace(spec.ell_min, spec.ell_max, spec.n_ell + 1)
    centers = np.round(0.5 * (edges[:-1] + edges[1:])).astype(np.int64)
    fsky = spec.area_deg2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)
    modes = np.array(
        [
            fsky * float(np.sum(2 * np.arange(int(round(a)), max(int(round(b)), int(round(a)) + 1)) + 1))
            for a, b in zip(edges[:-1], edges[1:])
        ],
        dtype=np.float64,
    )
    return centers, modes


def unions_summary_moments(
    prior: UnionsCalibrationPrior,
) -> Callable[[Mapping[str, Array], Mapping[str, Array]], dict[str, Array]]:
    """Return ``summary_fn(y, inp)`` for `selected_sample` calibration prior moments."""

    def _summary(y: Mapping[str, Array], inp: Mapping[str, Array]) -> dict[str, Array]:
        del inp
        mag_r = y["mag_r"]
        s2n = jnp.maximum(10.0 ** y["log_s2n"], 1.0)
        t_ratio = jnp.maximum(10.0 ** y["log_T_ratio"], 0.15)
        faint_exp = jnp.exp(jnp.clip((mag_r - prior.r_z0) / prior.dr_z, -10.0, 6.0))
        return {
            "faint_exp": faint_exp,
            "inv_t_ratio": 0.5 / t_ratio,
            "inv_s2n": 10.0 / s2n,
            "mean_mag_r": mag_r,
            "mean_log_s2n": y["log_s2n"],
            "mean_log_t": y["log_T_ratio"],
        }

    return _summary


def unions_cuts_bounds(
    phi: Float[ArrayLike, "3"],
    inp: Mapping[str, Array] | None = None,
) -> dict[str, tuple[Array | None, Array | None]]:
    """Map global cut vector ``(r_max, snr_min, t_ratio_min)`` to MDN box bounds."""
    del inp
    p = jnp.asarray(phi)
    return {
        "mag_r": (None, p[0]),
        "log_s2n": (jnp.log10(jnp.maximum(p[1], 1e-3)), None),
        "log_T_ratio": (jnp.log10(jnp.maximum(p[2], 1e-3)), None),
    }


def quadratic_log_weight(
    y: Mapping[str, Array],
    phi: Float[ArrayLike, "9"],
    inp: Mapping[str, Array] | None = None,
) -> Float[Array, "..."]:
    """Smooth 9-parameter quadratic per-object weight ``w(mag_r, log_s2n, log_T_ratio)``.

    Matches `docs/studies/selection-optimisation.md`:
    ``u = [mag_r - 23.0, log10(S/N / 20), log10(T / T_PSF)]``,
    ``ln w = 6 * tanh((alpha . u + sum_{a<=b} beta_{ab} u_a u_b) / 6)``.
    """
    del inp
    p = jnp.asarray(phi)
    u0 = y["mag_r"] - 23.0
    u1 = y["log_s2n"] - math.log10(20.0)
    u2 = y["log_T_ratio"]
    raw = (
        p[0] * u0
        + p[1] * u1
        + p[2] * u2
        + p[3] * u0 * u0
        + p[4] * u1 * u1
        + p[5] * u2 * u2
        + p[6] * u0 * u1
        + p[7] * u0 * u2
        + p[8] * u1 * u2
    )
    return jnp.exp(6.0 * jnp.tanh(raw / 6.0))


def unions_calibration_sigmas(
    moments: Mapping[str, Array],
    prior: UnionsCalibrationPrior,
) -> tuple[Float[Array, " b"], Float[Array, " b"]]:
    """Compute per-bin ``(sigma_dz, sigma_m)`` from `selected_sample` moments."""
    sig_dz = jnp.sqrt(prior.sigma_z0**2 + (prior.c_z * moments["faint_exp"]) ** 2)
    sig_m = jnp.sqrt(
        prior.sigma_m0**2
        + (prior.c_psf * moments["inv_t_ratio"]) ** 2
        + (prior.c_snr * moments["inv_s2n"]) ** 2
    )
    return sig_dz, sig_m


def unions_fisher_metrics(
    z_mid: Float[ArrayLike, " nz"],
    nz: Float[ArrayLike, " b nz"],
    n_eff: Float[ArrayLike, " b"],
    sigma_e: Float[ArrayLike, " b"],
    r_total: Float[ArrayLike, " b"],
    sigma_dz: Float[ArrayLike, " b"],
    sigma_m: Float[ArrayLike, " b"],
    spec: UnionsFisherSpec | None = None,
) -> dict[str, Array]:
    """Differentiable 15-parameter UNIONS cosmic-shear Fisher forecast.

    Returns marginalized ``sigma_s8``, ``sigma_om``, 2D ``fom_s8_om``
    (``1 / sqrt(det Cov(S8, Om))``), and the full ``(7 + 2B, 7 + 2B)`` Fisher matrix.
    """
    sp = default_unions_fisher_spec() if spec is None else spec
    z_mid_arr = jnp.asarray(z_mid)
    dtype = z_mid_arr.dtype
    nz_arr = jnp.asarray(nz, dtype=dtype)
    n_eff_arr = jnp.maximum(jnp.asarray(n_eff, dtype=dtype), 1e-6)
    sig_e_arr = jnp.asarray(sigma_e, dtype=dtype)
    r_tot_arr = jnp.maximum(jnp.asarray(r_total, dtype=dtype), 1e-3)
    sig_dz_arr = jnp.asarray(sigma_dz, dtype=dtype)
    sig_m_arr = jnp.asarray(sigma_m, dtype=dtype)

    n_bins = int(nz_arr.shape[0])
    ell_centers, ell_modes = _ell_grid(sp)
    n_modes = jnp.asarray(ell_modes, dtype=dtype)
    ii, jj = np.triu_indices(n_bins)

    noise = (sig_e_arr / r_tot_arr) ** 2 / (n_eff_arr * ARCMIN2_PER_SR)

    def data_vec(theta: Float[Array, " p"]) -> Float[Array, " pair ell"]:
        s8, om, h, ns, ob, a_ia, eta_ia = (
            theta[0],
            theta[1],
            theta[2],
            theta[3],
            theta[4],
            theta[5],
            theta[6],
        )
        dz = theta[7 : 7 + n_bins]
        m = theta[7 + n_bins : 7 + 2 * n_bins]
        cosmo = theory.Cosmology(
            omega_m=om,
            omega_b=ob,
            h=h,
            n_s=ns,
            sigma_8=s8 / jnp.sqrt(om / 0.3),
            A_s=None,
        )
        nz_s = spectra.shift_stretch_nz(z_mid_arr, nz_arr, shift=dz)
        tracer = spectra.WeakLensing(z_mid_arr, nz_s, a1=a_ia, eta1=eta_ia)
        cl = spectra.angular_cls(
            cosmo,
            [tracer],
            ell_centers,
            theory.nonlinear_matter_power,
            ell_limber=-1,
        )
        cl = cl * ((1.0 + m)[:, None] * (1.0 + m)[None, :])[:, :, None]
        return cl[ii, jj, :]

    theta0 = jnp.concatenate(
        [
            jnp.array(
                [sp.s8, sp.omega_m, sp.h, sp.n_s, sp.omega_b, sp.a_ia, sp.eta_ia],
                dtype=dtype,
            ),
            jnp.zeros(2 * n_bins, dtype=dtype),
        ]
    )
    cl0 = data_vec(theta0)
    jac = jax.jacfwd(data_vec)(theta0)

    c_tot = jnp.zeros((n_bins, n_bins, len(ell_centers)), dtype=dtype)
    c_tot = c_tot.at[ii, jj, :].set(cl0).at[jj, ii, :].set(cl0)
    c_tot = c_tot + jnp.diag(noise)[:, :, None]

    cov = (
        c_tot[ii[:, None], ii[None, :]] * c_tot[jj[:, None], jj[None, :]]
        + c_tot[ii[:, None], jj[None, :]] * c_tot[jj[:, None], ii[None, :]]
    ) / n_modes[None, None, :]

    fisher = jnp.sum(
        jax.vmap(lambda j_l, c_l: j_l.T @ jnp.linalg.solve(c_l, j_l), in_axes=(1, 2))(jac, cov),
        axis=0,
    )
    prior_sig = jnp.concatenate(
        [
            jnp.array(
                [
                    sp.prior_s8,
                    sp.prior_omega_m,
                    sp.prior_h,
                    sp.prior_n_s,
                    sp.prior_omega_b,
                    sp.prior_a_ia,
                    sp.prior_eta_ia,
                ],
                dtype=dtype,
            ),
            sig_dz_arr,
            sig_m_arr,
        ]
    )
    fisher = fisher + jnp.diag(1.0 / (prior_sig**2))
    cov_p = jnp.linalg.inv(fisher)
    cov_2d = cov_p[:2, :2]
    det_2d = jnp.maximum(cov_2d[0, 0] * cov_2d[1, 1] - cov_2d[0, 1] * cov_2d[1, 0], 1e-30)
    return {
        "sigma_s8": jnp.sqrt(jnp.maximum(cov_p[0, 0], 1e-30)),
        "sigma_om": jnp.sqrt(jnp.maximum(cov_p[1, 1], 1e-30)),
        "fom_s8_om": 1.0 / jnp.sqrt(det_2d),
        "fisher": fisher,
    }


def build_selection_objective(
    model: transfer.TransferModel,
    population: Mapping[str, ArrayLike],
    cond_base: Mapping[str, Any],
    prior: UnionsCalibrationPrior,
    *,
    mode: str = "cuts",
    fisher_spec: UnionsFisherSpec | None = None,
    fixed_sigmas: tuple[ArrayLike, ArrayLike] | None = None,
    base_cuts: tuple[float, float, float] | None = None,
    n_quad: int | None = None,
) -> tuple[Callable[[ArrayLike], Array], Callable[[ArrayLike], dict[str, Any]]]:
    """Construct ``(loss_fn, eval_fn)`` mapping ``phi`` to marginalized ``sigma(S_8)`` and full diagnostics.

    Parameters
    ----------
    mode
        ``"cuts"`` for 3-parameter global cuts ``(r_max, snr_min, t_ratio_min)`` or
        ``"weights"`` for 9-parameter smooth per-object weights over ``base_cuts``.
    fixed_sigmas
        If provided, ``(sigma_dz, sigma_m)`` are held constant at those arrays
        (testing the fixed-prior boundary-collapse failure mode).
    """
    sp = default_unions_fisher_spec() if fisher_spec is None else fisher_spec
    cond = dict(cond_base)
    cond["outputs"] = ("mag_r", "log_s2n", "log_T_ratio")
    cond["summary_fn"] = unions_summary_moments(prior)
    if mode == "cuts":
        cond["cuts_fn"] = unions_cuts_bounds
        cond["n_quad"] = int(4 if n_quad is None else n_quad)
    elif mode == "weights":
        bc = jnp.asarray(prior.fiducial_cuts if base_cuts is None else base_cuts, dtype=jnp.float64)
        cond["cuts_fn"] = lambda _phi, inp=None: unions_cuts_bounds(bc, inp)
        cond["weight_fn"] = quadratic_log_weight
        cond["n_quad"] = int(4 if n_quad is None else n_quad)
    else:
        raise ValueError(f"mode must be 'cuts' or 'weights', got {mode!r}")

    if "cache" not in cond:
        cond["cache"] = selection.prepare_sample_cache(model, population, cond)

    fixed_dz = None if fixed_sigmas is None else jnp.asarray(fixed_sigmas[0], dtype=jnp.float64)
    fixed_m = None if fixed_sigmas is None else jnp.asarray(fixed_sigmas[1], dtype=jnp.float64)

    def eval_fn(phi: ArrayLike) -> dict[str, Any]:
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        s = selection.selected_sample(phi_arr, model, population, cond)
        honest_dz, honest_m = unions_calibration_sigmas(s["moments"], prior)
        use_dz = honest_dz if fixed_dz is None else fixed_dz
        use_m = honest_m if fixed_m is None else fixed_m
        fm = unions_fisher_metrics(
            s["z_mid"],
            s["nz"],
            s["n_eff"],
            s["sigma_e"],
            s["R_total"],
            use_dz,
            use_m,
            sp,
        )
        out = dict(s)
        out["sigma_dz"] = use_dz
        out["sigma_m"] = use_m
        out["honest_sigma_dz"] = honest_dz
        out["honest_sigma_m"] = honest_m
        out["sigma_s8"] = fm["sigma_s8"]
        out["sigma_om"] = fm["sigma_om"]
        out["fom_s8_om"] = fm["fom_s8_om"]
        if fixed_sigmas is not None:
            fm_h = unions_fisher_metrics(
                s["z_mid"],
                s["nz"],
                s["n_eff"],
                s["sigma_e"],
                s["R_total"],
                honest_dz,
                honest_m,
                sp,
            )
            out["honest_sigma_s8"] = fm_h["sigma_s8"]
            out["honest_fom_s8_om"] = fm_h["fom_s8_om"]
        else:
            out["honest_sigma_s8"] = fm["sigma_s8"]
            out["honest_fom_s8_om"] = fm["fom_s8_om"]
        return out

    def loss_fn(phi: ArrayLike) -> Array:
        return eval_fn(phi)["sigma_s8"]

    return loss_fn, eval_fn


def optimise_global_cuts(
    model: transfer.TransferModel,
    population: Mapping[str, ArrayLike],
    cond_base: Mapping[str, Any],
    prior: UnionsCalibrationPrior,
    phi_init: ArrayLike | Sequence[float],
    *,
    fisher_spec: UnionsFisherSpec | None = None,
    fixed_sigmas: tuple[ArrayLike, ArrayLike] | None = None,
    maxiter: int = 40,
    n_quad: int = 4,
) -> dict[str, Any]:
    """Optimise global cuts ``(r_max, snr_min, t_ratio_min)`` via L-BFGS-B + ``jax.value_and_grad``."""
    loss_fn, eval_fn = build_selection_objective(
        model,
        population,
        cond_base,
        prior,
        mode="cuts",
        fisher_spec=fisher_spec,
        fixed_sigmas=fixed_sigmas,
        n_quad=n_quad,
    )
    val_grad = jax.jit(jax.value_and_grad(loss_fn))
    eval_jit = jax.jit(eval_fn)

    history: list[dict[str, Any]] = []
    bounds = list(zip(prior.cut_lo, prior.cut_hi))
    x0 = np.clip(np.asarray(phi_init, dtype=np.float64), prior.cut_lo, prior.cut_hi)

    def _cb(xk: np.ndarray) -> None:
        ev = eval_jit(jnp.asarray(xk, dtype=jnp.float64))
        history.append(
            {
                "phi": [float(v) for v in xk],
                "sigma_s8": float(ev["sigma_s8"]),
                "honest_sigma_s8": float(ev["honest_sigma_s8"]),
                "fom_s8_om": float(ev["honest_fom_s8_om"]),
            }
        )

    _cb(x0)

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = val_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(
        _obj,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=_cb,
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6},
    )
    final_ev = eval_jit(jnp.asarray(res.x, dtype=jnp.float64))
    return {
        "phi_init": [float(v) for v in x0],
        "phi_opt": [float(v) for v in res.x],
        "success": bool(res.success),
        "nfev": int(res.nfev),
        "nit": int(res.nit),
        "message": str(res.message),
        "history": history,
        "summary": {
            "sigma_s8": float(final_ev["sigma_s8"]),
            "honest_sigma_s8": float(final_ev["honest_sigma_s8"]),
            "fom_s8_om": float(final_ev["honest_fom_s8_om"]),
            "n_eff": [float(v) for v in final_ev["n_eff"]],
            "sigma_e": [float(v) for v in final_ev["sigma_e"]],
            "R_gamma": [float(v) for v in final_ev["R_gamma"]],
            "R_sel": [float(v) for v in final_ev["R_sel"]],
            "R_total": [float(v) for v in final_ev["R_total"]],
            "magnification_slope": [float(v) for v in final_ev["magnification_slope"]],
            "sigma_dz": [float(v) for v in final_ev["honest_sigma_dz"]],
            "sigma_m": [float(v) for v in final_ev["honest_sigma_m"]],
        },
    }


def optimise_smooth_weights(
    model: transfer.TransferModel,
    population: Mapping[str, ArrayLike],
    cond_base: Mapping[str, Any],
    prior: UnionsCalibrationPrior,
    phi_init: ArrayLike | Sequence[float] | None = None,
    *,
    base_cuts: tuple[float, float, float] | None = None,
    fisher_spec: UnionsFisherSpec | None = None,
    maxiter: int = 60,
    l2_reg: float = 1e-5,
    n_quad: int = 4,
) -> dict[str, Any]:
    """Optimise 9-parameter smooth per-object weights ``w(mag_r, S/N, T/T_PSF)`` via L-BFGS-B."""
    loss_fn, eval_fn = build_selection_objective(
        model,
        population,
        cond_base,
        prior,
        mode="weights",
        base_cuts=base_cuts,
        fisher_spec=fisher_spec,
        n_quad=n_quad,
    )

    def reg_loss(p: Array) -> Array:
        return loss_fn(p) + l2_reg * jnp.sum(p**2)

    val_grad = jax.jit(jax.value_and_grad(reg_loss))
    eval_jit = jax.jit(eval_fn)

    x0 = np.zeros(9, dtype=np.float64) if phi_init is None else np.asarray(phi_init, dtype=np.float64)
    bounds = [(-4.0, 4.0)] * 9
    history: list[dict[str, Any]] = []

    def _cb(xk: np.ndarray) -> None:
        ev = eval_jit(jnp.asarray(xk, dtype=jnp.float64))
        history.append(
            {
                "phi": [float(v) for v in xk],
                "sigma_s8": float(ev["sigma_s8"]),
                "fom_s8_om": float(ev["fom_s8_om"]),
            }
        )

    _cb(x0)

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = val_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(
        _obj,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=_cb,
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6},
    )
    final_ev = eval_jit(jnp.asarray(res.x, dtype=jnp.float64))
    return {
        "phi_opt": [float(v) for v in res.x],
        "success": bool(res.success),
        "nfev": int(res.nfev),
        "nit": int(res.nit),
        "message": str(res.message),
        "history": history,
        "summary": {
            "sigma_s8": float(final_ev["sigma_s8"]),
            "honest_sigma_s8": float(final_ev["honest_sigma_s8"]),
            "fom_s8_om": float(final_ev["honest_fom_s8_om"]),
            "n_eff": [float(v) for v in final_ev["n_eff"]],
            "sigma_e": [float(v) for v in final_ev["sigma_e"]],
            "R_gamma": [float(v) for v in final_ev["R_gamma"]],
            "R_sel": [float(v) for v in final_ev["R_sel"]],
            "R_total": [float(v) for v in final_ev["R_total"]],
            "magnification_slope": [float(v) for v in final_ev["magnification_slope"]],
            "sigma_dz": [float(v) for v in final_ev["honest_sigma_dz"]],
            "sigma_m": [float(v) for v in final_ev["honest_sigma_m"]],
        },
    }


def evaluate_balrog_oracle(
    oracle: Mapping[str, np.ndarray],
    weight_from_arm: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    prior: UnionsCalibrationPrior,
    *,
    z_edges: np.ndarray,
    density_scale: float,
    g_step: float = 0.02,
    dkappa: float = 0.02,
    fisher_spec: UnionsFisherSpec | None = None,
) -> dict[str, Any]:
    """Evaluate exact hard-cut or weighted statistics on a disjoint held-out Balrog oracle.

    Expects per-object arrays in ``oracle``:
    - ``bin_id`` ``(N,)`` in ``{0..B-1}``, ``tile_id`` ``(N,)``, ``z`` ``(N,)``,
      ``pop_weight`` ``(N,)``;
    - noshear arm: ``det_ns``, ``mag_r_ns``, ``s2n_ns``, ``t_ratio_ns``, ``e1_ns``,
      ``e2_ns``, ``r_gamma_ns``;
    - sheared arms ``1p, 1m, 2p, 2m``: ``det_{arm}``, ``mag_r_{arm}``, ``s2n_{arm}``,
      ``t_ratio_{arm}``, ``e1_{arm}``, ``e2_{arm}``;
    - optional magnification arms ``kp, km``: ``det_{arm}``, ``mag_r_{arm}``,
      ``s2n_{arm}``, ``t_ratio_{arm}``.

    Computes per-bin ``n_eff``, ``sigma_e``, ``z_mean``, ``R_gamma``, ``R_sel``,
    ``R_total``, ``magnification_slope``, marginalized ``sigma(S_8)``, and
    ``(S_8, Omega_m)`` FoM with delete-one-tile sky jackknife uncertainties.
    """
    sp = default_unions_fisher_spec() if fisher_spec is None else fisher_spec
    bin_id = np.asarray(oracle["bin_id"], dtype=np.int64)
    tile_id = np.asarray(oracle["tile_id"], dtype=np.int64)
    z = np.asarray(oracle["z"], dtype=np.float64)
    pop_w = np.asarray(oracle.get("pop_weight", np.ones_like(z)), dtype=np.float64)
    n_bins = int(sp.n_bins)
    dz = np.diff(z_edges)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])

    w_ns = np.asarray(
        weight_from_arm(
            oracle["det_ns"], oracle["mag_r_ns"], oracle["s2n_ns"], oracle["t_ratio_ns"]
        ),
        dtype=np.float64,
    )
    w_1p = np.asarray(
        weight_from_arm(
            oracle["det_1p"], oracle["mag_r_1p"], oracle["s2n_1p"], oracle["t_ratio_1p"]
        ),
        dtype=np.float64,
    )
    w_1m = np.asarray(
        weight_from_arm(
            oracle["det_1m"], oracle["mag_r_1m"], oracle["s2n_1m"], oracle["t_ratio_1m"]
        ),
        dtype=np.float64,
    )
    w_2p = np.asarray(
        weight_from_arm(
            oracle["det_2p"], oracle["mag_r_2p"], oracle["s2n_2p"], oracle["t_ratio_2p"]
        ),
        dtype=np.float64,
    )
    w_2m = np.asarray(
        weight_from_arm(
            oracle["det_2m"], oracle["mag_r_2m"], oracle["s2n_2m"], oracle["t_ratio_2m"]
        ),
        dtype=np.float64,
    )
    has_mag = "det_kp" in oracle and "det_km" in oracle
    if has_mag:
        w_kp = np.asarray(
            weight_from_arm(
                oracle["det_kp"], oracle["mag_r_kp"], oracle["s2n_kp"], oracle["t_ratio_kp"]
            ),
            dtype=np.float64,
        )
        w_km = np.asarray(
            weight_from_arm(
                oracle["det_km"], oracle["mag_r_km"], oracle["s2n_km"], oracle["t_ratio_km"]
            ),
            dtype=np.float64,
        )
    else:
        w_kp = w_km = None

    e1_ns = np.nan_to_num(np.asarray(oracle["e1_ns"], dtype=np.float64), nan=0.0)
    e2_ns = np.nan_to_num(np.asarray(oracle["e2_ns"], dtype=np.float64), nan=0.0)
    r_g_ns = np.nan_to_num(np.asarray(oracle["r_gamma_ns"], dtype=np.float64), nan=0.0)
    mag_ns = np.nan_to_num(np.asarray(oracle["mag_r_ns"], dtype=np.float64), nan=prior.r_z0)
    s2n_ns = np.maximum(np.nan_to_num(np.asarray(oracle["s2n_ns"], dtype=np.float64), nan=10.0), 1.0)
    tr_ns = np.maximum(np.nan_to_num(np.asarray(oracle["t_ratio_ns"], dtype=np.float64), nan=0.5), 0.15)

    def _eval_subset(sub_mask: np.ndarray) -> dict[str, Any]:
        pw = pop_w * sub_mask
        pw_tot = max(float(np.sum(pw)), 1e-30)
        n_eff = np.zeros(n_bins, dtype=np.float64)
        sigma_e = np.zeros(n_bins, dtype=np.float64)
        z_mean = np.zeros(n_bins, dtype=np.float64)
        r_gamma = np.zeros(n_bins, dtype=np.float64)
        r_sel = np.zeros(n_bins, dtype=np.float64)
        r_tot = np.zeros(n_bins, dtype=np.float64)
        dlnn_dk = np.full(n_bins, np.nan, dtype=np.float64)
        nz = np.zeros((n_bins, len(z_mid)), dtype=np.float64)
        m_faint = np.zeros(n_bins, dtype=np.float64)
        m_inv_t = np.zeros(n_bins, dtype=np.float64)
        m_inv_s = np.zeros(n_bins, dtype=np.float64)

        for b in range(n_bins):
            mb = (bin_id == b) & sub_mask
            w1 = pw[mb] * w_ns[mb]
            w2 = pw[mb] * (w_ns[mb] ** 2)
            s1 = max(float(np.sum(w1)), 1e-30)
            s2 = max(float(np.sum(w2)), 1e-30)

            n_eff[b] = density_scale * (s1**2) / (pw_tot * s2)
            ve = 0.5 * float(np.sum(w2 * (e1_ns[mb] ** 2 + e2_ns[mb] ** 2)))
            sigma_e[b] = math.sqrt(max(ve / s2, 1e-30))
            r_gamma[b] = float(np.sum(w1 * r_g_ns[mb])) / s1

            # Exact paired sheared-arm selection response:
            # R_sel = 0.5 * ( (<e1>_{1p} - <e1>_{1m})/(2g) + (<e2>_{2p} - <e2>_{2m})/(2g) )
            # using noshear e1, e2 weighted by sheared-arm selection weights (Sheldon & Huff 2017)
            w1p = pw[mb] * w_1p[mb]
            w1m = pw[mb] * w_1m[mb]
            w2p = pw[mb] * w_2p[mb]
            w2m = pw[mb] * w_2m[mb]
            e1_1p = float(np.sum(w1p * e1_ns[mb])) / max(float(np.sum(w1p)), 1e-30)
            e1_1m = float(np.sum(w1m * e1_ns[mb])) / max(float(np.sum(w1m)), 1e-30)
            e2_2p = float(np.sum(w2p * e2_ns[mb])) / max(float(np.sum(w2p)), 1e-30)
            e2_2m = float(np.sum(w2m * e2_ns[mb])) / max(float(np.sum(w2m)), 1e-30)
            r_sel[b] = 0.5 * ((e1_1p - e1_1m) / (2.0 * g_step) + (e2_2p - e2_2m) / (2.0 * g_step))
            r_tot[b] = r_gamma[b] + r_sel[b]

            if has_mag and w_kp is not None and w_km is not None:
                n_kp = float(np.sum(pw[mb] * w_kp[mb]))
                n_km = float(np.sum(pw[mb] * w_km[mb]))
                dlnn_dk[b] = (n_kp - n_km) / (2.0 * dkappa * s1)

            w_nz = w1 * np.maximum(r_g_ns[mb], 0.0)
            hist, _ = np.histogram(z[mb], bins=z_edges, weights=w_nz)
            norm = max(float(np.sum(hist * dz)), 1e-30)
            nz[b] = hist / norm
            z_mean[b] = float(np.sum(nz[b] * z_mid * dz))

            faint = np.exp(np.clip((mag_ns[mb] - prior.r_z0) / prior.dr_z, -10.0, 6.0))
            m_faint[b] = float(np.sum(w1 * faint)) / s1
            m_inv_t[b] = float(np.sum(w1 * (0.5 / tr_ns[mb]))) / s1
            m_inv_s[b] = float(np.sum(w1 * (10.0 / s2n_ns[mb]))) / s1

        sig_dz, sig_m = unions_calibration_sigmas(
            {
                "faint_exp": jnp.asarray(m_faint),
                "inv_t_ratio": jnp.asarray(m_inv_t),
                "inv_s2n": jnp.asarray(m_inv_s),
            },
            prior,
        )
        fm = unions_fisher_metrics(
            jnp.asarray(z_mid),
            jnp.asarray(nz),
            jnp.asarray(n_eff),
            jnp.asarray(sigma_e),
            jnp.asarray(r_tot),
            sig_dz,
            sig_m,
            sp,
        )
        return {
            "n_eff": n_eff,
            "sigma_e": sigma_e,
            "z_mean": z_mean,
            "nz": nz,
            "R_gamma": r_gamma,
            "R_sel": r_sel,
            "R_total": r_tot,
            "magnification_slope": dlnn_dk,
            "sigma_dz": np.asarray(sig_dz, dtype=np.float64),
            "sigma_m": np.asarray(sig_m, dtype=np.float64),
            "sigma_s8": float(fm["sigma_s8"]),
            "fom_s8_om": float(fm["fom_s8_om"]),
        }

    full = _eval_subset(np.ones(len(z), dtype=bool))
    tiles = np.unique(tile_id)
    n_t = len(tiles)
    if n_t >= 2:
        jk_runs = [_eval_subset(tile_id != t) for t in tiles]

        def _jk_err(key: str) -> np.ndarray | float:
            vals = np.array([r[key] for r in jk_runs], dtype=np.float64)
            mean = np.mean(vals, axis=0)
            err = np.sqrt((n_t - 1.0) / n_t * np.sum((vals - mean) ** 2, axis=0))
            return float(err) if np.ndim(err) == 0 else err

        errs = {
            k: _jk_err(k)
            for k in (
                "n_eff",
                "sigma_e",
                "z_mean",
                "R_gamma",
                "R_sel",
                "R_total",
                "magnification_slope",
                "sigma_s8",
                "fom_s8_om",
            )
        }
    else:
        errs = {}

    return {"full": full, "jk_err": errs, "n_tiles": int(n_t)}
