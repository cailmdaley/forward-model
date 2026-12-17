"""Emulated catalogue-level observation: ``observe(c, cond, latents) -> c_hat``.

Applies a fitted `TransferModel` held in ``cond["transfer"]`` to a truth
catalogue ``c`` and survey conditions ``cond``, returning a measured catalogue
dict with rows aligned to ``c`` and a ``weight`` column:

- `observe`: smooth, differentiable weights ``p_det * p_cut``, using the exact
  analytic marginal CDF (`transfer.measurement_marginal_cdf`) for a single-column
  cut on a measured output and soft sigmoid edges for multi-column cuts.
- `observe_sampled`: hard Bernoulli detection and hard cuts from the explicit
  latents, for mock-making and closure tests.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from . import transfer

__all__ = ["draw_latents", "observe", "observe_sampled"]


def draw_latents(
    key: Array,
    cond: Mapping[str, Any],
    n: int,
    *,
    dtype: Any = jnp.float32,
) -> dict[str, Array]:
    """Draw the explicit latent dict for `observe` and `observe_sampled`."""
    return transfer.draw_latents(key, cond["transfer"], n, dtype=dtype)


def _magnify_catalog(c: Mapping[str, ArrayLike]) -> dict[str, Array]:
    """Apply lensing convergence magnification ``mu = (1 - kappa)^(-2)`` when ``kappa`` is present."""
    out = {k: jnp.asarray(v) for k, v in c.items()}
    if "kappa" not in out:
        return out
    kappa = out["kappa"]
    mu = (1.0 - kappa) ** (-2.0)
    dm = -2.5 * jnp.log10(mu)
    sqrt_mu = jnp.sqrt(mu)
    for k, v in list(out.items()):
        if k == "mag" or k.startswith("mag_"):
            out[k] = v + dm
        elif k == "flux" or k.startswith("flux_"):
            out[k] = v * mu
        elif k in ("size", "hlr"):
            out[k] = v * sqrt_mu
    return out


def _needed_inputs(model: transfer.TransferModel) -> tuple[str, ...]:
    names: list[str] = list(model.detection.input_names)
    for layer in (model.measurement, model.shapes, model.response):
        if layer is not None:
            for name in layer.input_names:
                if name not in names:
                    names.append(name)
    return tuple(names)


def _build_inputs(
    model: transfer.TransferModel,
    c_lensed: Mapping[str, Array],
    cond: Mapping[str, Any],
    n: int,
) -> dict[str, Array]:
    features = cond.get("features")
    if features is not None:
        return {k: jnp.asarray(v) for k, v in features(c_lensed, cond).items()}
    inputs: dict[str, Array] = {}
    for name in _needed_inputs(model):
        if name in c_lensed:
            inputs[name] = c_lensed[name]
        else:
            inputs[name] = jnp.broadcast_to(jnp.asarray(cond[name]), (n,))
    return inputs


def _pair_column(
    primary: Mapping[str, Any],
    fallback: Mapping[str, Any] | None,
    vec_key: str,
    c1_key: str,
    c2_key: str,
    n: int,
    dtype: Any,
) -> Array | None:
    for src in (primary, fallback):
        if src is None:
            continue
        if vec_key in src:
            arr = jnp.asarray(src[vec_key], dtype=dtype)
            return jnp.broadcast_to(arr, (n, 2))
        if c1_key in src and c2_key in src:
            a1 = jnp.broadcast_to(jnp.asarray(src[c1_key], dtype=dtype), (n,))
            a2 = jnp.broadcast_to(jnp.asarray(src[c2_key], dtype=dtype), (n,))
            return jnp.stack([a1, a2], axis=-1)
    return None


def _marginal_cut_prob(
    model: transfer.Measurement,
    inputs: Mapping[str, Array],
    col: str,
    lo: Any,
    hi: Any,
    n: int,
    dtype: Any,
) -> Array:
    zeros = {name: jnp.zeros(n, dtype=dtype) for name in model.output_names}
    if lo is None and hi is not None:
        return transfer.measurement_marginal_cdf(
            model, inputs, {**zeros, col: jnp.broadcast_to(jnp.asarray(hi, dtype=dtype), (n,))}
        )[col]
    if lo is not None and hi is None:
        return 1.0 - transfer.measurement_marginal_cdf(
            model, inputs, {**zeros, col: jnp.broadcast_to(jnp.asarray(lo, dtype=dtype), (n,))}
        )[col]
    if lo is not None and hi is not None:
        cdf_hi = transfer.measurement_marginal_cdf(
            model, inputs, {**zeros, col: jnp.broadcast_to(jnp.asarray(hi, dtype=dtype), (n,))}
        )[col]
        cdf_lo = transfer.measurement_marginal_cdf(
            model, inputs, {**zeros, col: jnp.broadcast_to(jnp.asarray(lo, dtype=dtype), (n,))}
        )[col]
        return cdf_hi - cdf_lo
    return jnp.ones(n, dtype=dtype)


def _run(
    c: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
    latents: Mapping[str, ArrayLike] | None,
    *,
    sampled: bool,
) -> dict[str, Array]:
    model: transfer.TransferModel = cond["transfer"]
    c_lensed = _magnify_catalog(c)
    n = next(iter(c_lensed.values())).shape[0]
    inputs = _build_inputs(model, c_lensed, cond, n)
    dtype = next(iter(inputs.values())).dtype

    e_int = e_psf = gamma = None
    if model.shapes is not None:
        e_int = _pair_column(c_lensed, None, "e_int", "e1_int", "e2_int", n, dtype)
        if e_int is None:
            e_int = jnp.zeros((n, 2), dtype=dtype)
        e_psf = _pair_column(c_lensed, cond, "e_psf", "psf_e1", "psf_e2", n, dtype)
        if e_psf is None:
            e_psf = jnp.zeros((n, 2), dtype=dtype)
        if model.response is not None:
            gamma = _pair_column(c_lensed, None, "gamma", "gamma1", "gamma2", n, dtype)
            if gamma is None:
                gamma = jnp.zeros((n, 2), dtype=dtype)

    raw = transfer.apply(
        model,
        inputs,
        latents,
        selection="sample" if sampled else "expected",
        e_int=e_int,
        e_psf=e_psf,
        gamma=gamma,
        chunk_size=int(cond.get("chunk_size", 65_536)),
    )

    p_det = raw["p_det"]
    det_weight = raw["weight"]
    sel: Mapping[str, tuple[Any, ...]] = cond.get("selection") or {}

    if not sel:
        weight = det_weight
    elif sampled:
        keep = jnp.ones(n, dtype=bool)
        for col, spec in sel.items():
            lo, hi = spec[0], spec[1]
            val = raw[col] if col in raw else inputs[col]
            if lo is not None:
                keep = keep & (val >= jnp.asarray(lo, dtype=val.dtype))
            if hi is not None:
                keep = keep & (val <= jnp.asarray(hi, dtype=val.dtype))
        weight = det_weight * keep.astype(p_det.dtype)
    elif (
        len(sel) == 1
        and model.measurement is not None
        and next(iter(sel)) in model.measurement.output_names
    ):
        col = next(iter(sel))
        lo, hi = sel[col][0], sel[col][1]
        p_cut = _marginal_cut_prob(model.measurement, inputs, col, lo, hi, n, p_det.dtype)
        weight = p_det * p_cut
    else:
        width_default = cond.get("selection_width", 0.05)
        p_cut = jnp.ones(n, dtype=p_det.dtype)
        for col, spec in sel.items():
            lo, hi = spec[0], spec[1]
            w = (
                spec[2]
                if len(spec) > 2
                else (width_default[col] if isinstance(width_default, Mapping) else width_default)
            )
            val = raw[col] if col in raw else inputs[col]
            w_arr = jnp.asarray(w, dtype=val.dtype)
            if lo is not None:
                p_cut = p_cut * jax.nn.sigmoid((val - jnp.asarray(lo, dtype=val.dtype)) / w_arr)
            if hi is not None:
                p_cut = p_cut * jax.nn.sigmoid((jnp.asarray(hi, dtype=val.dtype) - val) / w_arr)
        weight = p_det * p_cut

    c_hat: dict[str, Array] = {}
    if "ra" in c_lensed:
        c_hat["ra"] = c_lensed["ra"]
    if "dec" in c_lensed:
        c_hat["dec"] = c_lensed["dec"]
    c_hat["p_det"] = p_det
    c_hat["weight"] = weight
    if model.measurement is not None:
        for name in model.measurement.output_names:
            c_hat[name] = raw[name]
    if model.shapes is not None:
        c_hat["e1"] = raw["e"][:, 0]
        c_hat["e2"] = raw["e"][:, 1]
    return c_hat


def observe(
    c: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
    latents: Mapping[str, ArrayLike] | None = None,
) -> dict[str, Array]:
    """Observe a truth catalogue through the fitted `TransferModel` in ``cond["transfer"]``.

    Returns a measured catalogue dict with rows aligned to ``c``. ``weight`` is
    the detection probability times the selection probability: exact via
    `transfer.measurement_marginal_cdf` for a single-column cut on a measured
    output, or soft sigmoid edges for multi-column cuts. Differentiable with
    respect to cut parameters in ``cond["selection"]``, convergence
    ``c["kappa"]``, and survey conditions in ``cond``.
    """
    return _run(c, cond, latents, sampled=False)


def observe_sampled(
    c: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
    latents: Mapping[str, ArrayLike],
) -> dict[str, Array]:
    """Observe a truth catalogue with hard Bernoulli detection and hard cuts from ``latents``.

    Shares the exact output structure and shapes of `observe`; undetected or
    rejected rows carry ``weight = 0``.
    """
    return _run(c, cond, latents, sampled=True)
