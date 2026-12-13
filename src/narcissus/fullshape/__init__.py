"""Differentiable 3D full-shape redshift-space clustering tools."""

from __future__ import annotations

import importlib

_SUBMODULES = frozenset({"mocks"})

__all__ = ["mocks"]


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
