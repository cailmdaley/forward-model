"""Differentiable 3D full-shape galaxy clustering and 2D lensing joint modeling."""

from __future__ import annotations

import importlib

_SUBMODULES = frozenset({"eft", "estimators", "covariance", "window", "joint", "mocks"})

__all__ = ["joint"]


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
