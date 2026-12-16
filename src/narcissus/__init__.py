"""Differentiable JAX spherical lightcone forward model.

The `pixel` subpackage needs GalSim and is imported explicitly (`import narcissus.pixel`).
Submodules are imported lazily on attribute access so pure-JAX modules like
`narcissus.theory` work even in environments without optional SHT (`jaxbind`/`ducc0`)
dependencies.
"""

from __future__ import annotations

import importlib

_SUBMODULES = frozenset(
    {
        "alignments",
        "baryons",
        "blending",
        "bmode_nulls",
        "catalog",
        "cmb",
        "condition",
        "contracts",
        "euclid_blends",
        "euclid_dr1_morphology",
        "euclid_dr1_selection_colorgrad",
        "frostz",
        "fullshape",
        "galaxies",
        "lensing",
        "lognormal",
        "megacam_chromatic_psf",
        "nbody",
        "population",
        "psf",
        "raytrace",
        "redshift",
        "redshift_clustering",
        "selection",
        "sht",
        "skymaps",
        "sources",
        "spectra",
        "theory",
        "transfer",
    }
)

__all__ = [
    "alignments",
    "baryons",
    "blending",
    "bmode_nulls",
    "born_lensing",
    "catalog",
    "cmb",
    "condition",
    "contracts",
    "euclid_blends",
    "euclid_dr1_morphology",
    "euclid_dr1_selection_colorgrad",
    "frostz",
    "fullshape",
    "galaxies",
    "lensing",
    "lognormal",
    "megacam_chromatic_psf",
    "nbody",
    "observe_cmb",
    "population",
    "psf",
    "raytrace",
    "redshift",
    "redshift_clustering",
    "selection",
    "sht",
    "skymaps",
    "sources",
    "spectra",
    "stream_born_lensing",
    "stream_born_lensing_from_key",
    "theory",
    "transfer",
]


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in ("born_lensing", "stream_born_lensing", "stream_born_lensing_from_key"):
        val = getattr(importlib.import_module(".lensing", __name__), name)
        globals()[name] = val
        return val
    if name == "observe_cmb":
        val = importlib.import_module(".cmb", __name__).observe_cmb
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
