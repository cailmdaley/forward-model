"""Differentiable 3D full-shape redshift-space galaxy clustering tools for `narcissus`.

Submodules are imported lazily on attribute access so each component (`eft`,
`window`, `estimators`, `covariance`, `mocks`, `joint`) can be used
independently without importing optional dependencies.
"""

from __future__ import annotations

import importlib

_SUBMODULES = frozenset(
    {
        "covariance",
        "eft",
        "estimators",
        "joint",
        "mocks",
        "window",
    }
)

_EFT_EXPORTS = frozenset(
    {
        "EFTLoopTable",
        "EFTParams",
        "ap_parameters",
        "coevolution_bias",
        "eft_loop_table",
        "eft_multipoles",
        "eft_multipoles_from_cosmology",
        "eft_pk_mu",
        "eft_xi_from_cosmology",
        "eft_xi_multipoles",
        "linear_growth_rate",
        "pk_to_xi_multipoles",
        "sigma3_sq",
        "split_wiggle_nowiggle",
        "xi_to_wp",
    }
)

__all__ = sorted(_SUBMODULES | _EFT_EXPORTS)


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _EFT_EXPORTS:
        val = getattr(importlib.import_module(".eft", __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
