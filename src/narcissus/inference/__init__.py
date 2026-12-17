"""Inference: optional samplers, smooth parameter transforms, and neural posterior estimation.

- `transforms`: logit bijections between unconstrained reals and bounded boxes, plus
  a pytree flattening helper for `log_density`.
- `sample`: one adapter over NUTS, MCLMC, and Nautilus consuming `log_density(position) -> scalar`.
- `posterior`: conditional normalizing flows (`flowjax` + `optax`) for neural posterior
  estimation and simulation-based coverage checks.

All modules load on first use; nothing outside `narcissus.inference` imports `blackjax`.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["posterior", "transforms"],
    {
        "posterior": ["Posterior", "coverage", "fit_posterior"],
        "sample": ["sample"],
        "transforms": ["from_box", "log_det_to_box", "to_box", "unconstrain"],
    },
)
