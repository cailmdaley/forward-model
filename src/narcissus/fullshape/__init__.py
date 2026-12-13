"""Full-shape 3D galaxy clustering tools in JAX.

Submodules are imported lazily so each component (estimators, covariance,
theory, window, mocks, joint) can be used independently.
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

__all__ = ["covariance", "estimators"]


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
