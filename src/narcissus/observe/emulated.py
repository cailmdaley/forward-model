"""Emulated catalogue-level observation: ``observe(c, cond, latents) -> c_hat``.

Catalogue schema
----------------
- ``c``: length-``n`` arrays ``mag``, ``hlr`` (arcsec), optional ``kappa``,
  ``ra``, ``dec``, ``e_int`` ``(n, 2)`` (required with a shapes layer),
  ``gamma`` ``(n, 2)`` (required with a shear-response layer), and any extra
  input columns used by the model (e.g. ``blend_flux``, ``blend_dmag``,
  ``blend_dist``).
- ``cond``: ``transfer`` (`TransferModel`), optional ``selection`` mapping
  column names to ``(lo, hi)`` or ``(lo, hi, width)``, ``e_psf`` ``(2,)`` or
  ``(n, 2)`` (required with a shapes layer), optional ``features(c_lensed,
  cond) -> inputs``, and any condition columns used by the model.
- ``c_hat``: aligned arrays ``ra``, ``dec`` (when in ``c``), ``p_det``,
  ``weight``, ``model.measurement.output_names``, and ``e`` ``(n, 2)`` (when
  ``model.shapes`` is set).
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float

from . import transfer

__all__ = ["draw_latents", "log_density", "observe", "observe_sampled"]


def draw_latents(
    key: Array, cond: Mapping[str, Any], n: int, *, dtype: Any = jnp.float32
) -> dict[str, Array]:
    """Draw the explicit latent dict for `observe` and `observe_sampled`."""
    return transfer.draw_latents(key, cond["transfer"], n, dtype=dtype)


# @sc [decision:magnification_ownership,label:invariant] emulated-magnify-once
# Applies exact nonlinear magnification mu = 1 / ((1 - kappa)^2 - |gamma|^2) once to pre-lensing mag/flux and hlr.
def _magnify(c: Mapping[str, ArrayLike]) -> dict[str, Array]:
    out = {k: jnp.asarray(v) for k, v in c.items()}
    if "kappa" not in out and "gamma" not in out:
        return out
    kappa = out["kappa"] if "kappa" in out else 0.0
    g2 = jnp.sum(out["gamma"] ** 2, axis=-1) if "gamma" in out else 0.0
    mu = 1.0 / ((1.0 - kappa) ** 2 - g2)
    dm = -2.5 * jnp.log10(mu)
    for k in list(out):
        if k == "mag" or k.startswith("mag_"):
            out[k] = out[k] + dm
        elif k == "flux" or k.startswith("flux_"):
            out[k] = out[k] * mu
    if "hlr" in out:
        out["hlr"] = out["hlr"] * jnp.sqrt(mu)
    return out


def _build_inputs(
    model: transfer.TransferModel, c_lensed: Mapping[str, Array], cond: Mapping[str, Any], n: int
) -> dict[str, Array]:
    if "features" in cond:
        return {k: jnp.asarray(v) for k, v in cond["features"](c_lensed, cond).items()}
    names = dict.fromkeys(
        name
        for layer in (model.detection, model.measurement, model.shapes, model.response, model.coupling)
        if layer is not None
        for name in layer.input_names
    )
    derived: dict[str, Array] = {}
    if ("e_sq" in names and "e_sq" not in c_lensed and "e_sq" not in cond) or (
        "e_dot_psf" in names and "e_dot_psf" not in c_lensed and "e_dot_psf" not in cond
    ):
        if "e" in c_lensed:
            e_l = c_lensed["e"]
        else:
            e_int = c_lensed["e_int"]
            gamma = c_lensed["gamma"] if "gamma" in c_lensed else jnp.zeros_like(e_int)
            e_l = transfer.lensed_ellipticity(e_int, gamma, c_lensed.get("kappa"))
        derived["e_sq"] = jnp.sum(e_l ** 2, axis=-1)
        if "e_dot_psf" in names:
            e_psf = jnp.broadcast_to(jnp.asarray(cond["e_psf"], dtype=e_l.dtype), (n, 2))
            derived["e_dot_psf"] = jnp.sum(e_l * e_psf, axis=-1)
    return {
        name: (
            c_lensed[name]
            if name in c_lensed
            else (derived[name] if name in derived else jnp.broadcast_to(jnp.asarray(cond[name]), (n,)))
        )
        for name in names
    }


def _selection_weight(
    model: transfer.TransferModel,
    inputs: Mapping[str, Array],
    raw: Mapping[str, Array],
    cond: Mapping[str, Any],
    n: int,
    *,
    sampled: bool,
) -> Array:
    p_det, weight = raw["p_det"], raw["weight"]
    sel: Mapping[str, tuple[Any, ...]] = cond.get("selection") or {}
    if not sel:
        return weight
    if sampled:
        keep = jnp.ones(n, dtype=bool)
        for col, spec in sel.items():
            val = raw[col] if col in raw else inputs[col]
            if spec[0] is not None:
                keep = keep & (val >= jnp.asarray(spec[0], dtype=val.dtype))
            if spec[1] is not None:
                keep = keep & (val <= jnp.asarray(spec[1], dtype=val.dtype))
        return weight * keep.astype(p_det.dtype)
    if len(sel) == 1 and model.measurement is not None and next(iter(sel)) in model.measurement.output_names:
        col = next(iter(sel))
        lo, hi = sel[col][0], sel[col][1]
        zeros = {name: jnp.zeros(n, dtype=p_det.dtype) for name in model.measurement.output_names}
        cdf = lambda v: transfer.measurement_marginal_cdf(
            model.measurement, inputs, {**zeros, col: jnp.broadcast_to(jnp.asarray(v, dtype=p_det.dtype), (n,))}
        )[col]
        lo_cdf = cdf(lo) if lo is not None else 0.0
        hi_cdf = cdf(hi) if hi is not None else 1.0
        return weight * (hi_cdf - lo_cdf)
    p_cut = jnp.ones(n, dtype=p_det.dtype)
    for col, spec in sel.items():
        val = raw[col] if col in raw else inputs[col]
        w = jnp.asarray(spec[2] if len(spec) > 2 else 0.05, dtype=val.dtype)
        if spec[0] is not None:
            p_cut = p_cut * jax.nn.sigmoid((val - jnp.asarray(spec[0], dtype=val.dtype)) / w)
        if spec[1] is not None:
            p_cut = p_cut * jax.nn.sigmoid((jnp.asarray(spec[1], dtype=val.dtype) - val) / w)
    return weight * p_cut


def _apply_frostz_passthrough(
    c_lensed: Mapping[str, Array],
    raw: Mapping[str, Array],
    frostz_cfg: Mapping[str, Any],
    dtype: Any,
) -> dict[str, Array]:
    """Differentiable Stage 4 pass-through from emulated 6-band Tractor fluxes into ``frostz``."""
    from ..redshift import frostz

    grid = frostz_cfg["grid"]
    params = frostz_cfg["params"]
    bands = tuple(frostz_cfg.get("bands", ("u", "g", "r", "i", "z", "z2")))
    zp_ab = float(frostz_cfg.get("zp_ab", 23.9))
    soft_meas = float(frostz_cfg.get("flux_soft", 0.05))
    prior = str(frostz_cfg.get("prior", "learnt"))
    volume_prior = frostz_cfg.get("volume_prior")
    gaap_scale = frostz_cfg.get("gaap_scale")

    flux_list, err_list, ok_list = [], [], []
    for b in bands:
        if f"flux_{b}" in raw:
            fb = jnp.asarray(raw[f"flux_{b}"], dtype=dtype)
        elif f"dmag_{b}" in raw and f"mag_{b}" in c_lensed:
            f_true = 10.0 ** (-0.4 * (jnp.asarray(c_lensed[f"mag_{b}"], dtype=dtype) - zp_ab))
            lup_t = zp_ab - 2.5 * math.log10(soft_meas) - (2.5 / math.log(10.0)) * jnp.arcsinh(f_true / (2.0 * soft_meas))
            lup_m = jnp.clip(lup_t + jnp.asarray(raw[f"dmag_{b}"], dtype=dtype), 8.0, 38.0)
            fb = 2.0 * soft_meas * jnp.sinh((zp_ab - 2.5 * math.log10(soft_meas) - lup_m) * (math.log(10.0) / 2.5))
        else:
            raise KeyError(f"frostz pass-through requires flux_{b} or (dmag_{b} + mag_{b})")
        if f"fluxerr_{b}" in raw:
            eb = jnp.asarray(raw[f"fluxerr_{b}"], dtype=dtype)
        elif f"log_fluxerr_{b}" in raw:
            eb = 10.0 ** jnp.clip(jnp.asarray(raw[f"log_fluxerr_{b}"], dtype=dtype), -6.0, 6.0)
        elif f"log_flux_err_{b}" in raw:
            eb = 10.0 ** jnp.clip(jnp.asarray(raw[f"log_flux_err_{b}"], dtype=dtype), -6.0, 6.0)
        else:
            raise KeyError(f"frostz pass-through requires fluxerr_{b} or log_fluxerr_{b}")
        flux_list.append(fb)
        err_list.append(jnp.maximum(eb, 1e-6))
        ok_list.append(jnp.isfinite(fb) & jnp.isfinite(eb) & (eb > 0.0))

    flux = jnp.stack(flux_list, axis=-1)
    err = jnp.stack(err_list, axis=-1)
    ok = jnp.stack(ok_list, axis=-1)
    if gaap_scale is not None:
        gs = jnp.asarray(gaap_scale, dtype=dtype)
        if gs.ndim == 1:
            gs = gs[:, None]
        flux = flux * gs
        err = err * gs
    elif "gaap_scale_r" in raw:
        gs = jnp.clip(jnp.asarray(raw["gaap_scale_r"], dtype=dtype), 0.2, 2.0)[:, None]
        flux = flux * gs
        err = err * gs

    default_bp = tuple(i for i in (2, 3, 1, 0) if i < len(bands)) or (0,)
    band_priority = tuple(frostz_cfg.get("band_priority", default_bp))
    ref_mag = frostz.reference_magnitude(flux, ok, band_priority=band_priority, zp_ab=zp_ab)
    ln_pz, aux = frostz.log_posterior_z(
        grid, params, flux, err, ok, ref_mag, prior=prior, volume_prior=volume_prior, return_aux=True
    )
    tw = jnp.exp(grid.lntw)
    sm = frostz.posterior_summaries(ln_pz, grid.zg, tw)
    out: dict[str, Array] = {
        "z_phot": sm["z50"],
        "z_mean": sm["zmean"],
        "z_sigma": 0.5 * (sm["z84"] - sm["z16"]),
        "odds": sm["odds"],
    }
    if "b_ln_zk" in frostz_cfg and "v_dcr_zk" in frostz_cfg:
        b_ln, v_dcr = frostz.posterior_chromatic_moments(
            aux["lnp_zk"], frostz_cfg["b_ln_zk"], frostz_cfg["v_dcr_zk"], grid.lntw
        )
        out["b_ln"] = b_ln
        out["v_dcr"] = v_dcr
    if "bin_edges" in frostz_cfg:
        out["bin_prob"] = frostz.tomographic_weights(jnp.exp(ln_pz), grid.zg, frostz_cfg["bin_edges"])
    return out


def _run(
    c: Mapping[str, ArrayLike], cond: Mapping[str, Any], latents: Mapping[str, ArrayLike] | None, *, sampled: bool
) -> dict[str, Array]:
    model: transfer.TransferModel = cond["transfer"]
    c_lensed = _magnify(c)
    n = next(iter(c_lensed.values())).shape[0]
    inputs = _build_inputs(model, c_lensed, cond, n)
    dtype = next(iter(inputs.values())).dtype
    e_int = jnp.asarray(c_lensed["e_int"], dtype=dtype) if model.shapes is not None else None
    e_psf = jnp.broadcast_to(jnp.asarray(cond["e_psf"], dtype=dtype), (n, 2)) if model.shapes is not None else None
    gamma = jnp.asarray(c_lensed["gamma"], dtype=dtype) if (model.shapes is not None and model.response is not None) else None

    raw = transfer.apply(
        model, inputs, latents, selection="sample" if sampled else "expected",
        e_int=e_int, e_psf=e_psf, gamma=gamma,
    )
    c_hat: dict[str, Array] = {k: c_lensed[k] for k in ("ra", "dec") if k in c_lensed}
    c_hat["p_det"] = raw["p_det"]
    weight = _selection_weight(model, inputs, raw, cond, n, sampled=sampled)
    if "weight" in c_lensed:
        weight = weight * jnp.asarray(c_lensed["weight"], dtype=weight.dtype)
    c_hat["weight"] = weight
    if model.measurement is not None:
        c_hat.update({name: raw[name] for name in model.measurement.output_names})
    if model.shapes is not None:
        c_hat["e"] = raw["e"]
    if "frostz" in cond and cond["frostz"] is not None:
        c_hat.update(_apply_frostz_passthrough(c_lensed, raw, cond["frostz"], dtype))
    return c_hat


def log_density(
    c: Mapping[str, ArrayLike], c_hat: Mapping[str, ArrayLike], cond: Mapping[str, Any]
) -> Float[Array, " n"]:
    """Exact per-object joint log density ``log p(c_hat | c, cond)`` under ``cond["transfer"]``.

    For detected rows (``weight > 0`` or ``p_det > 0.5``), sums
    ``log P_det + log p_measurement + log p_shapes``; for undetected rows,
    returns ``log(1 - P_det)``. Double-``where`` guarded so NaN measured columns
    on undetected rows produce finite gradients with respect to ``c`` and ``cond``.
    """
    model: transfer.TransferModel = cond["transfer"]
    c_lensed = _magnify(c)
    n = next(iter(c_lensed.values())).shape[0]
    inputs = _build_inputs(model, c_lensed, cond, n)
    dtype = next(iter(inputs.values())).dtype

    det = (
        jnp.asarray(c_hat["weight"]) > 0.0
        if "weight" in c_hat
        else jnp.asarray(c_hat["p_det"]) > 0.5
    )
    e_obs_raw = jnp.asarray(c_hat["e"], dtype=dtype) if (model.shapes is not None and "e" in c_hat) else None
    e_obs_safe = jnp.where(det[:, None], e_obs_raw, jnp.zeros_like(e_obs_raw)) if e_obs_raw is not None else None
    p_det_hit = jnp.clip(
        transfer.detection_probability(model.detection, inputs, e=e_obs_safe).astype(dtype),
        1e-7,
        1.0 - 1e-7,
    )
    p_det_miss = jnp.clip(
        transfer.detection_probability(model.detection, inputs, e=None).astype(dtype),
        1e-7,
        1.0 - 1e-7,
    )
    lp = jnp.where(det, jnp.log(p_det_hit), jnp.log1p(-p_det_miss))

    if model.measurement is not None:
        out_safe = {
            name: jnp.where(det, jnp.asarray(c_hat[name], dtype=dtype), model.measurement.out_mean[i].astype(dtype))
            for i, name in enumerate(model.measurement.output_names)
        }
        lp_meas = transfer.measurement_log_prob(model.measurement, inputs, out_safe).astype(dtype)
        lp = lp + jnp.where(det, lp_meas, jnp.zeros_like(lp_meas))

    if model.shapes is not None and e_obs_safe is not None:
        e_int = jnp.asarray(c_lensed["e_int"], dtype=dtype)
        e_psf = jnp.broadcast_to(jnp.asarray(cond["e_psf"], dtype=dtype), (n, 2))
        gamma = jnp.asarray(c_lensed["gamma"], dtype=dtype) if (model.response is not None and "gamma" in c_lensed) else None
        lp_shape = transfer.shapes_log_prob(
            model.shapes, inputs, e_int, e_psf, e_obs_safe, response=model.response, gamma=gamma
        ).astype(dtype)
        lp = lp + jnp.where(det, lp_shape, jnp.zeros_like(lp_shape))
    return lp


# @sc [decision:recipe_observation_contract,decision:observe_and_transfer.observation_layer,label:contract] observe-uniform-aligned-signature
# Analytic and emulated backends share observe(c, cond, latents) -> c_hat while pixels takes (c, cond, seed=0); all return length-n arrays aligned 1-to-1 to c with static shapes via weight.
def observe(
    c: Mapping[str, ArrayLike], cond: Mapping[str, Any], latents: Mapping[str, ArrayLike] | None = None
) -> dict[str, Array]:
    """Observe ``c`` through ``cond["transfer"]`` with smooth selection weights."""
    return _run(c, cond, latents, sampled=False)


def observe_sampled(
    c: Mapping[str, ArrayLike], cond: Mapping[str, Any], latents: Mapping[str, ArrayLike]
) -> dict[str, Array]:
    """Observe ``c`` with hard Bernoulli detection and hard cuts from ``latents``."""
    return _run(c, cond, latents, sampled=True)
